import torch
import transformer

def test_dim():
    cfg = {"emb_dim":32, "context_length":16, "n_heads":4, "drop_rate":0.1, "qkv_bias":True}
    tb = transformer.TransformerBlock(cfg)
    x = torch.randn(2, 8, 32)

    out = tb(x)
    assert out.shape == (2, 8, 32), f"Expected output shape (2, 8, 32), got {out.shape}"
    assert torch.isfinite(out).all(), "Output contains NaN or Inf values"

def test_norm_layers_and_gradients():
    cfg = {"emb_dim": 32, "context_length": 16, "n_heads": 4, "drop_rate": 0.1, "qkv_bias": True}
    block = transformer.TransformerBlock(cfg)

    assert block.norm1 is not block.norm2, "norm1 and norm2 must be separate LayerNorm instances"

    x = torch.randn(2, 8, 32, requires_grad=True)
    out = block(x)
    out.sum().backward()

    assert x.grad is not None, "Expected x.grad to be populated after backward()"
    assert torch.any(x.grad != 0), "Expected non-zero gradients for input x"

    for name, module in [
        ("att", block.att),
        ("norm1", block.norm1),
        ("norm2", block.norm2),
        ("ff", block.ff),
    ]:
        params = [p for p in module.parameters() if p.requires_grad]
        assert len(params) > 0, f"Expected trainable parameters in {name}"
        assert all(p.grad is not None for p in params), f"Missing gradient in {name}"
        assert any(torch.any(p.grad != 0) for p in params), f"All gradients are zero in {name}"


def test_causality():
    cfg = {"emb_dim": 32, "context_length": 16, "n_heads": 4, "drop_rate": 0.1, "qkv_bias": True}
    block = transformer.TransformerBlock(cfg)
    block.eval()

    torch.manual_seed(0)
    x = torch.randn(2, 8, 32)
    x_mod = x.clone()
    x_mod[:, -1, :] += 10.0

    with torch.no_grad():
        out = block(x)
        out_mod = block(x_mod)

    assert torch.allclose(out[:, :-1, :], out_mod[:, :-1, :]), (
        "Earlier tokens changed when modifying only the last token (causality violated)"
    )
    assert not torch.allclose(out[:, -1, :], out_mod[:, -1, :]), (
        "Last token output did not change after modifying the last input token"
    )

if __name__ == "__main__":
    test_dim()
    test_norm_layers_and_gradients()
    test_causality()
    print("All tests passed!")
    