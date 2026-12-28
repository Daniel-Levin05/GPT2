from pathlib import Path
import urllib.request

import torch

from config import GPT_CONFIG_124M
from generate import generate, text_to_token_ids, token_ids_to_text
from gpt import GPTModel

GPT2_SMALL_URL = (
    "https://huggingface.co/rasbt/gpt2-from-scratch-pytorch/"
    "resolve/main/gpt2-small-124M.pth"
)

# Maps Raschka's checkpoint keys to our modular GPTEmbedding structure
RASCHKA_TO_LOCAL_KEY_MAP = {
    "tok_emb.weight": "emb.token_embedding.weight",
    "pos_emb.weight": "emb.position_embedding.weight",
}


def download_gpt2_weights(file_path: str | Path = "gpt2-small-124M.pth") -> Path:
    path = Path(file_path)
    if not path.exists():
        print(f"Downloading OpenAI GPT-2 (124M) weights to {path}...")
        urllib.request.urlretrieve(GPT2_SMALL_URL, path)
    return path


def remap_raschka_state_dict(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return {RASCHKA_TO_LOCAL_KEY_MAP.get(k, k): v for k, v in state_dict.items()}


def load_pretrained_gpt2(
    model: GPTModel,
    weights_path: str | Path,
    device: torch.device,
) -> GPTModel:
    raw_state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    remapped_state_dict = remap_raschka_state_dict(raw_state_dict)
    model.load_state_dict(remapped_state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


if __name__ == "__main__":
    import tiktoken

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_file = download_gpt2_weights("gpt2-small-124M.pth")

    cfg = GPT_CONFIG_124M.copy()
    cfg["context_length"] = 1024
    model = GPTModel(cfg)
    model = load_pretrained_gpt2(model, weights_file, device)

    tokenizer = tiktoken.get_encoding("gpt2")
    start_context = "Every effort moves you"
    prompt_ids = text_to_token_ids(start_context, tokenizer).to(device)

    torch.manual_seed(123)
    token_ids = generate(
        model=model,
        idx=prompt_ids,
        max_new_tokens=25,
        context_size=cfg["context_length"],
        temperature=1.0,
        top_k=25,
    )
    print("Output text:\n", token_ids_to_text(token_ids, tokenizer))
