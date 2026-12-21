import torch
import layers

def test_layerNorm():
    x = torch.rand(2, 5, 16)
    LN = layers.LayerNorm(16)
    out = LN(x)
    assert x.shape == out.shape, "Shape mismatch between input and output"
    assert torch.allclose(torch.mean(out, -1, keepdim=True), torch.zeros(2, 5, 1), atol=1e-4), "Mean is not zero after LayerNorm"
    assert torch.allclose(torch.std(out, -1, keepdim=True, unbiased=False), torch.ones(2, 5, 1), atol=1e-4), "Standard deviation is not one after LayerNorm"
    x = torch.full((2, 3, 16), 5.0)
    out = LN(x)
    assert not torch.isnan(out).any(), "LayerNorm should not produce NaN for constant input"

def test_GELU():
    x = torch.rand(2, 4, 8)
    gelu = layers.GELU()
    out = gelu(x)
    assert x.shape == out.shape, "Shape mismatch between input and output"
    x = torch.tensor([-1.0, 0.0, 10.0])
    out = gelu(x)
    assert out[0] < 0, "GELU output for negative input should be negative"
    assert out[1] == 0, "GELU output for zero input should be zero"
    assert torch.allclose(out[2], torch.tensor(10.0), atol=1e-4), "GELU output for large positive input should be close to input"   

def test_FeedForward():
    cfg = {"emb_dim": 16}
    ff = layers.FeedForward(cfg)
    x = torch.rand(2, 5, 16)
    out = ff(x)
    assert x.shape == out.shape, "Shape mismatch between input and output"
    x_changed = x.clone()
    change = torch.rand(16)
    x_changed[:, 0, :] = change
    out_changed = ff(x_changed)
    assert torch.allclose(out[:, 1:, :], out_changed[:, 1:, :]), "FeedForward output should only change for modified input positions"

if __name__ == "__main__":
    test_layerNorm()
    test_GELU()
    test_FeedForward()
    print("All tests passed!")