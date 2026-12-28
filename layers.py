import torch
import torch.nn as nn
import math

class LayerNorm(nn.Module):

    def __init__(self, emb_dim: int):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, -1, keepdim= True)
        var = torch.var(x, -1, keepdim=True, unbiased=False)
        centered = (x - avg) / torch.sqrt(var + self.eps)

        return (self.scale*centered) + self.shift

class GELU(nn.Module):

    def __init__(self):
        super().__init__()
        self.coef = math.sqrt(2.0 / math.pi)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5*x * (1 + torch.tanh(self.coef*(x + 0.044715*torch.pow(x,3))))

class FeedForward(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        emb_dim = cfg["emb_dim"]
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


# ---------------- Qwen3 components (Portfolio 3 owns this section) ----------------

class RMSNorm(nn.Module):
    """Root-mean-square normalization: x / rms(x) * scale. No mean subtraction, no shift.

    Portfolio 2 also uses this class for QK-Norm (with dim = head_dim),
    so it is worth implementing and merging first.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Portfolio 3: implement RMSNorm")


class SwiGLUFeedForward(nn.Module):
    """Gated feed-forward: W2( SiLU(W1 x) * W3 x ).

    hidden_dim defaults to about 8/3 * emb_dim so the parameter count stays close
    to GPT-2's 4 * emb_dim MLP (three matrices instead of two).
    """

    def __init__(self, cfg: dict):
        super().__init__()
        emb_dim = cfg["emb_dim"]
        hidden = cfg.get("ff_hidden_dim") or int(8 * emb_dim / 3)
        self.hidden_dim = hidden
        # Portfolio 3: create the three linear layers here (no bias, as in Qwen3).

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Portfolio 3: implement SwiGLU")


def make_norm(cfg: dict, dim: int) -> nn.Module:
    """LayerNorm or RMSNorm, chosen by cfg["use_rmsnorm"]."""
    return RMSNorm(dim) if cfg.get("use_rmsnorm", False) else LayerNorm(dim)


def make_feedforward(cfg: dict) -> nn.Module:
    """GPT-2 MLP or SwiGLU, chosen by cfg["use_swiglu"]."""
    return SwiGLUFeedForward(cfg) if cfg.get("use_swiglu", False) else FeedForward(cfg)
