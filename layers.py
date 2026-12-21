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


    

    
     


    
