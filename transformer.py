import torch
import torch.nn as nn
from attention import MultiHeadAttention
from layers import FeedForward, LayerNorm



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
        )
        # Position-wise feed-forward network
        self.ff = FeedForward(cfg)
        # Separate LayerNorm layers for Pre-LN architecture (before attention and before FF)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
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
    



                

        

    
    
