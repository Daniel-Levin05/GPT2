import torch
import torch.nn as nn
from attention import MultiHeadAttention
from layers import make_feedforward, make_norm



class TransformerBlock(nn.Module):

    def __init__(self, cfg: dict):
        super().__init__()
        # Multi-head causal self-attention layer
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            dropout=cfg["drop_rate"],
            num_heads=cfg["n_heads"],
            qkv_bias=cfg["qkv_bias"],
            # Qwen3 options (all off by default = GPT-2)
            num_kv_heads=cfg.get("n_kv_heads", cfg["n_heads"]) if cfg.get("use_gqa", False) else cfg["n_heads"],
            use_qk_norm=cfg.get("use_qk_norm", False),
            use_rope=cfg.get("use_rope", False),
            rope_base=cfg.get("rope_base", 10_000),
        )
        # Position-wise feed-forward network: GPT-2 MLP or SwiGLU (cfg["use_swiglu"])
        self.ff = make_feedforward(cfg)
        # Separate norm layers for Pre-LN architecture: LayerNorm or RMSNorm (cfg["use_rmsnorm"])
        self.norm1 = make_norm(cfg, cfg["emb_dim"])
        self.norm2 = make_norm(cfg, cfg["emb_dim"])
        # Dropout applied before adding back the residual (skip) connection
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Sub-layer 1: Pre-LN -> Multi-Head Attention -> Dropout -> Residual connection
        skip = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + skip

        # Sub-layer 2: Pre-LN -> Feed-Forward -> Dropout -> Residual connection
        skip = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + skip

        return x
    



                

        

    
    
