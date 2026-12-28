from pathlib import Path
import tempfile

import torch

from gpt import GPTModel
from pretrained import load_pretrained_gpt2, remap_raschka_state_dict

SMALL_CFG = {
    "vocab_size": 256,
    "context_length": 16,
    "emb_dim": 64,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": True,
}


def test_remap_and_strict_load():
    torch.manual_seed(42)
    device = torch.device("cpu")

    source_model = GPTModel(SMALL_CFG).to(device)
    source_model.eval()

    # Simulate Raschka's checkpoint naming convention
    reverse_map = {
        "emb.token_embedding.weight": "tok_emb.weight",
        "emb.position_embedding.weight": "pos_emb.weight",
    }
    raschka_sd = {reverse_map.get(k, k): v.clone() for k, v in source_model.state_dict().items()}

    remapped = remap_raschka_state_dict(raschka_sd)
    assert "emb.token_embedding.weight" in remapped
    assert "emb.position_embedding.weight" in remapped
    assert "tok_emb.weight" not in remapped
    assert "pos_emb.weight" not in remapped

    target_model = GPTModel(SMALL_CFG)
    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / "mock_gpt2.pth"
        torch.save(raschka_sd, ckpt_path)
        loaded_model = load_pretrained_gpt2(target_model, ckpt_path, device)

    assert not loaded_model.training, "Loaded pretrained model should be in eval mode."

    idx = torch.randint(0, SMALL_CFG["vocab_size"], (2, 8), device=device)
    with torch.no_grad():
        out_src = source_model(idx)
        out_loaded = loaded_model(idx)
    assert torch.allclose(out_src, out_loaded), "Loaded model logits differ from source checkpoint."


if __name__ == "__main__":
    test_remap_and_strict_load()
    print("All pretrained tests passed!")
