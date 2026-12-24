import torch
import gpt
from config import GPT_CONFIG_124M

def test_dim_type_and_Numerical_Correctness():

    cfg= {"vocab_size":100, "context_length": 16, "emb_dim": 32,
                   "n_heads": 4, "n_layers": 2, "drop_rate": 0.1, "qkv_bias": True}
    x = torch.randint(0, 100, (2,8))
    model = gpt.GPTModel(cfg)
    out  = model(x)

    assert out.shape == (2,8, cfg["vocab_size"]), f"Expected output shape (2, 8, {cfg['vocab_size']}), got {out.shape}"
    assert out.dtype == torch.float32, f"Expected dtype torch.float32, got {out.dtype}"
    assert not out.isnan().any(), "Output contains NaN values"
    assert not out.isinf().any(), "Output contains Inf values"

def test_param_sum():
    model = gpt.GPTModel(GPT_CONFIG_124M)
    total_params = sum(p.numel() for p in model.parameters())
    
    assert total_params == 163037184, f"Expected 163,037,184 total parameters, got {total_params:,}"
    non_head_params = total_params - sum(p.numel() for p in model.out_head.parameters())
    assert non_head_params == 124439808, f"Expected 124,439,808 parameters without out_head (weight tying), got {non_head_params:,}"

    x = torch.randint(1,100,(1,4))
    with torch.no_grad():
        out = model(x)
    
    assert out.shape == (1,4,50257), f"Expected output shape (1, 4, 50257), got {out.shape}"

def test_edge_case():
    cfg = {
        "vocab_size": 100,
        "context_length": 16,
        "emb_dim": 32,
        "n_heads": 4,
        "n_layers": 2,
        "drop_rate": 0.1,
        "qkv_bias": True,
    }
    model = gpt.GPTModel(cfg)
    model.eval()

    too_long = torch.randint(0, cfg["vocab_size"], (2, cfg["context_length"] + 1))
    with torch.no_grad():
        try:
            model(too_long)
            assert False, "Expected ValueError when sequence length exceeds context_length."
        except ValueError:
            pass

    torch.manual_seed(0)
    in_idx = torch.randint(0, cfg["vocab_size"], (2, 8))
    in_idx_mod = in_idx.clone()
    in_idx_mod[:, -1] = (in_idx_mod[:, -1] + 1) % cfg["vocab_size"]

    with torch.no_grad():
        logits = model(in_idx)
        logits_mod = model(in_idx_mod)

    assert torch.allclose(logits[:, :-1, :], logits_mod[:, :-1, :]), (
        "Earlier token logits changed when modifying only the last token (causality violated)."
    )
    assert not torch.allclose(logits[:, -1, :], logits_mod[:, -1, :]), (
        "Last token logits did not change after modifying the last input token."
    )

if __name__ == "__main__":
    test_dim_type_and_Numerical_Correctness()
    test_param_sum()
    test_edge_case()
    print("All tetsts passed!")



