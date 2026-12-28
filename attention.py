import torch
import torch.nn as nn

from layers import RMSNorm
from rope import apply_rope


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA: repeat each K/V head n_rep times so K and V match the number of query heads.

    Args:
        x: (batch, num_kv_heads, seq_len, head_dim)
        n_rep: num_heads // num_kv_heads
    Returns:
        (batch, num_kv_heads * n_rep, seq_len, head_dim). Query heads 0..n_rep-1
        share K/V head 0, the next n_rep share head 1, and so on.
    """
    if n_rep == 1:
        return x  # plain multi-head attention, nothing to repeat
    raise NotImplementedError("Portfolio 2: implement repeat_kv for GQA")


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention layer.

    With the default arguments this is exactly the original GPT-2 attention.
    The Qwen3 options are:
      num_kv_heads < num_heads -> grouped-query attention (Portfolio 2)
      use_qk_norm              -> RMSNorm on q and k per head (Portfolio 2)
      use_rope                 -> rotary position embedding on q and k (Portfolio 1)
    """

    mask: torch.Tensor

    def __init__(self, d_in: int, d_out: int, context_length: int,
                dropout: float, num_heads: int, qkv_bias: bool = True,
                num_kv_heads: int | None = None, use_qk_norm: bool = False,
                use_rope: bool = False, rope_base: float = 10_000):
        super().__init__()
        # Ensure output dimension splits evenly across all attention heads
        if d_out % num_heads != 0:
            raise ValueError(f"d_out ({d_out}) must be divisible by num_heads ({num_heads})")

        num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        if num_heads % num_kv_heads != 0:
            raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})")

        self.d_out = d_out
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_out // num_heads  # Dimension handled by each head
        self.context_length = context_length
        self.use_qk_norm = use_qk_norm
        self.use_rope = use_rope
        self.rope_base = rope_base

        if use_rope and self.head_dim % 2 != 0:
            raise ValueError(f"RoPE needs an even head_dim, got {self.head_dim}")

        # Linear projections. Queries keep num_heads heads; keys and values get
        # num_kv_heads heads (equal to num_heads unless GQA is on).
        kv_dim = num_kv_heads * self.head_dim
        self.W_query = nn.Linear(in_features=d_in, out_features=d_out, bias=qkv_bias)
        self.W_key = nn.Linear(in_features=d_in, out_features=kv_dim, bias=qkv_bias)
        self.W_value = nn.Linear(in_features=d_in, out_features=kv_dim, bias=qkv_bias)
        # Final linear layer to combine concatenated head outputs
        self.out_proj = nn.Linear(in_features=d_out, out_features=d_out)

        # QK-Norm: one RMSNorm over head_dim, shared by all heads (as in Qwen3)
        if use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

        # Dropout applied to attention weights for regularization
        self.dropout = nn.Dropout(dropout)

        # Upper-triangular causal mask (1s above diagonal mask out future tokens);
        # registered as a buffer so it moves with the model's device without being trained
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for multi-head attention.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, d_in).
        """
        B, T, _ = x.shape  # Batch size and sequence length

        if T > self.context_length:
            raise ValueError(f"Input context length ({T}) exceeds maximum context length ({self.context_length})")

        # Project input embeddings into queries, keys, and values
        Q = self.W_query(x)  # (B, T, num_heads * head_dim)
        K = self.W_key(x)    # (B, T, num_kv_heads * head_dim)
        V = self.W_value(x)  # (B, T, num_kv_heads * head_dim)

        # Split into heads and swap axes to (B, heads, T, head_dim)
        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # ---- Qwen3 hooks. The order is fixed here: QK-Norm, then RoPE, then GQA repeat. ----
        if self.use_qk_norm:                      # Portfolio 2
            Q = self.q_norm(Q)
            K = self.k_norm(K)
        if self.use_rope:                         # Portfolio 1
            Q = apply_rope(Q, self.rope_base)
            K = apply_rope(K, self.rope_base)
        n_rep = self.num_heads // self.num_kv_heads
        K = repeat_kv(K, n_rep)                   # Portfolio 2
        V = repeat_kv(V, n_rep)

        # Compute unnormalized attention scores via dot product: (B, H, T, T)
        attn_scores = Q @ K.transpose(2, 3)

        # Slice the causal mask to the current sequence length and convert to boolean
        cond = self.mask[:T, :T].bool()
        # Mask out future positions with -inf so their softmax probability becomes 0
        masked_attn_scores = attn_scores.masked_fill(cond, -torch.inf)

        # Scale by sqrt(head_dim) for numerical stability, then normalize with softmax
        attn_weights = torch.softmax(masked_attn_scores / (self.head_dim ** 0.5), dim=-1)  # (B, H, T, T)
        attn_weights_drop = self.dropout(attn_weights)

        # Weighted sum of values per head: (B, H, T, head_dim)
        Z_heads = attn_weights_drop @ V

        # Concatenate all heads back into (B, T, d_out) and apply final output projection
        res = Z_heads.transpose(1, 2).contiguous().view(B, T, self.d_out)
        res = self.out_proj(res)
        return res
