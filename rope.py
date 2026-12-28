import torch

# Portfolio 1 owns this file.


def apply_rope(x: torch.Tensor, base: float = 10_000) -> torch.Tensor:
    """Rotate x by its position along the sequence (rotary position embedding).

    Args:
        x: (batch, num_heads, seq_len, head_dim). num_heads may be any value,
           so the same function serves both Q (n_heads) and K (n_kv_heads under GQA).
           head_dim must be even.
        base: frequency base (cfg["rope_base"]).

    Returns:
        A tensor of the same shape. Position t is rotated by angle t * theta_i
        in each 2-D pair i of head_dim. Positions always start at 0
        (we do not implement a KV-cache).
    """
    raise NotImplementedError("Portfolio 1: implement RoPE")
