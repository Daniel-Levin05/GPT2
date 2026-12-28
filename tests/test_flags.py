"""Tests for the Qwen3 flag skeleton.

1. With every flag off the model must be exactly the original GPT-2
   (same parameters, same outputs), so pretrained weights still load with strict=True.
2. Each flag builds the right structure.
3. A forward pass with each flag on. These are marked xfail until the owner implements
   the component; when a component is done its test turns into XPASS, then remove the
   xfail mark so the test guards it from then on.
"""
import pytest
import torch

import gpt

BASE_CFG = {
    "vocab_size": 100, "context_length": 16, "emb_dim": 32,
    "n_heads": 4, "n_layers": 2, "drop_rate": 0.0, "qkv_bias": True,
}

ALL_OFF = {
    "use_rope": False, "rope_base": 10_000,
    "use_gqa": False, "n_kv_heads": 4,
    "use_qk_norm": False, "use_rmsnorm": False,
    "use_swiglu": False, "ff_hidden_dim": None,
}


def make_model(**flags):
    torch.manual_seed(0)
    return gpt.GPTModel({**BASE_CFG, **flags}).eval()


def test_all_flags_off_is_original_gpt2():
    original = make_model()            # config with no flag keys at all
    flagged = make_model(**ALL_OFF)    # every flag present and False
    assert original.state_dict().keys() == flagged.state_dict().keys()
    flagged.load_state_dict(original.state_dict(), strict=True)

    idx = torch.randint(0, BASE_CFG["vocab_size"], (2, 8))
    with torch.no_grad():
        assert torch.equal(original(idx), flagged(idx))


def test_n_kv_heads_ignored_when_gqa_off():
    model = make_model(use_gqa=False, n_kv_heads=2)
    att = model.trf_blocks[0].att
    assert att.num_kv_heads == BASE_CFG["n_heads"]


def test_gqa_shrinks_key_value_projections():
    model = make_model(use_gqa=True, n_kv_heads=2)
    att = model.trf_blocks[0].att
    head_dim = BASE_CFG["emb_dim"] // BASE_CFG["n_heads"]
    assert att.W_query.out_features == BASE_CFG["emb_dim"]
    assert att.W_key.out_features == 2 * head_dim
    assert att.W_value.out_features == 2 * head_dim


def test_gqa_rejects_uneven_groups():
    with pytest.raises(ValueError):
        make_model(use_gqa=True, n_kv_heads=3)   # 4 heads cannot split into 3 groups


def test_rope_removes_learned_position_embedding():
    model = make_model(use_rope=True)
    assert not any("position_embedding" in name for name, _ in model.named_parameters())


FLAG_CASES = {
    "rope": {"use_rope": True},
    "gqa": {"use_gqa": True, "n_kv_heads": 2},
    "qk_norm": {"use_qk_norm": True},
    "rmsnorm": {"use_rmsnorm": True},
    "swiglu": {"use_swiglu": True},
    "all_qwen3": {"use_rope": True, "use_gqa": True, "n_kv_heads": 2,
                  "use_qk_norm": True, "use_rmsnorm": True, "use_swiglu": True},
}


@pytest.mark.xfail(raises=NotImplementedError, strict=False,
                   reason="component not implemented yet")
@pytest.mark.parametrize("flags", FLAG_CASES.values(), ids=FLAG_CASES.keys())
def test_forward_with_flag(flags):
    model = make_model(**flags)
    idx = torch.randint(0, BASE_CFG["vocab_size"], (2, 8))
    with torch.no_grad():
        out = model(idx)
    assert out.shape == (2, 8, BASE_CFG["vocab_size"])
    assert torch.isfinite(out).all()
