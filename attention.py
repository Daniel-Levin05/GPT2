import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention layer."""

    mask: torch.Tensor

    def __init__(self, d_in: int, d_out: int, context_length: int,
                dropout: float, num_heads: int, qkv_bias: bool = True,):
        super().__init__()
        # Ensure output dimension splits evenly across all attention heads
        if d_out % num_heads != 0:
            raise ValueError(f"d_out ({d_out}) must be divisible by num_heads ({num_heads})")
        
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads  # Dimension handled by each head
        self.context_length = context_length

        # Linear projections for queries, keys, and values (d_in -> d_out)
        self.W_query = nn.Linear(in_features=d_in, out_features=d_out, bias=qkv_bias)
        self.W_key = nn.Linear(in_features=d_in, out_features=d_out, bias=qkv_bias)
        self.W_value = nn.Linear(in_features=d_in, out_features=d_out, bias=qkv_bias)
        # Final linear layer to combine concatenated head outputs
        self.out_proj = nn.Linear(in_features=d_out, out_features=d_out)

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

        # Project input embeddings into queries, keys, and values: (B, T, d_out)
        Q = self.W_query(x)
        K = self.W_key(x)
        V = self.W_value(x)

        # Split d_out into (num_heads, head_dim) and swap axes to (B, H, T, head_dim)
        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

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

        



                        
