import tiktoken
import torch
import torch.nn as nn

import gpt
from generate import generate, text_to_token_ids, token_ids_to_text

SMALL_CFG = {
    "vocab_size": 256,
    "context_length": 16,
    "emb_dim": 64,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.1,
    "qkv_bias": True,
}


def test_text_token_round_trip():
    tokenizer = tiktoken.get_encoding("gpt2")
    samples = [
        "Hello, world! Testing GPT-2 text generation.",
        "First document.<|endoftext|>Second document.",
        "<|endoftext|>",
    ]

    for text in samples:
        token_ids = text_to_token_ids(text, tokenizer)
        assert token_ids.ndim == 2 and token_ids.size(0) == 1 and token_ids.size(1) > 0, (
            f"Expected shape (1, T) with T > 0, got {tuple(token_ids.shape)}"
        )
        assert token_ids.dtype == torch.long, f"Expected dtype torch.long, got {token_ids.dtype}"

        recovered = token_ids_to_text(token_ids, tokenizer)
        assert recovered == text, f"Round-trip mismatch: expected {text!r}, got {recovered!r}"


def test_greedy_determinism_and_cropping():
    torch.manual_seed(42)
    model = gpt.GPTModel(SMALL_CFG)
    model.eval()

    batch_size = 2
    start_len = 12
    max_new_tokens = 10
    context_size = SMALL_CFG["context_length"]  # 16

    idx = torch.randint(0, SMALL_CFG["vocab_size"], (batch_size, start_len))

    # Final length is 22 > context_size (16), verifying context cropping avoids ValueError
    out1 = generate(
        model,
        idx,
        max_new_tokens=max_new_tokens,
        context_size=context_size,
        temperature=0.0,
    )
    out2 = generate(
        model,
        idx,
        max_new_tokens=max_new_tokens,
        context_size=context_size,
        temperature=0.0,
    )

    expected_shape = (batch_size, start_len + max_new_tokens)
    assert out1.shape == expected_shape, f"Expected shape {expected_shape}, got {tuple(out1.shape)}"
    assert torch.equal(out1, out2), "Greedy generation is not deterministic across identical runs."


def test_temperature_and_top_k_batch():
    torch.manual_seed(42)
    model = gpt.GPTModel(SMALL_CFG)
    model.eval()

    batch_size = 2
    start_len = 8
    max_new_tokens = 10
    vocab_size = SMALL_CFG["vocab_size"]
    context_size = SMALL_CFG["context_length"]

    idx = torch.randint(0, vocab_size, (batch_size, start_len))

    out = generate(
        model,
        idx,
        max_new_tokens=max_new_tokens,
        context_size=context_size,
        temperature=1.0,
        top_k=5,
    )
    expected_shape = (batch_size, start_len + max_new_tokens)
    assert out.shape == expected_shape, f"Expected shape {expected_shape}, got {tuple(out.shape)}"
    assert (out >= 0).all() and (out < vocab_size).all(), (
        f"Generated token IDs out of range [0, {vocab_size})."
    )

    # top_k=1 leaves only the argmax token, so it must match greedy decoding
    out_top1 = generate(
        model,
        idx,
        max_new_tokens=max_new_tokens,
        context_size=context_size,
        temperature=1.0,
        top_k=1,
    )
    out_greedy = generate(
        model,
        idx,
        max_new_tokens=max_new_tokens,
        context_size=context_size,
        temperature=0.0,
    )
    assert torch.equal(out_top1, out_greedy), "top_k=1 sampling should match greedy decoding."


class MockEOSModel(nn.Module):
    def __init__(self, vocab_size: int, eos_id: int, stop_step: int = 3):
        super().__init__()
        self.vocab_size = vocab_size
        self.eos_id = eos_id
        self.stop_step = stop_step
        self.calls = 0

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        batch_size, seq_len = idx.shape
        logits = torch.zeros(batch_size, seq_len, self.vocab_size, device=idx.device)
        next_tok = self.eos_id if self.calls == self.stop_step else (self.eos_id + 1) % self.vocab_size
        logits[:, -1, next_tok] = 100.0
        return logits


def test_early_stopping_and_gpu():
    eos_id = 7
    stop_step = 3
    start_len = 4
    mock_model = MockEOSModel(vocab_size=32, eos_id=eos_id, stop_step=stop_step)
    idx = torch.randint(0, 32, (2, start_len))

    out = generate(
        mock_model,
        idx,
        max_new_tokens=10,
        context_size=16,
        temperature=0.0,
        eos_id=eos_id,
    )

    assert mock_model.calls == stop_step, f"Expected early stop at step {stop_step}, ran {mock_model.calls} steps."
    assert out.shape == (2, start_len + stop_step - 1), (
        f"Expected shape (2, {start_len + stop_step - 1}), got {tuple(out.shape)}"
    )
    assert (out[:, start_len:] != eos_id).all(), "eos_id should not be appended to the output."

    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_model = gpt.GPTModel(SMALL_CFG).to(device)
        gpu_idx = torch.randint(0, SMALL_CFG["vocab_size"], (2, 8), device=device)
        gpu_out = generate(
            gpu_model,
            gpu_idx,
            max_new_tokens=6,
            context_size=SMALL_CFG["context_length"],
            temperature=1.0,
            top_k=5,
        )
        assert gpu_out.device.type == "cuda", f"Expected output on cuda, got {gpu_out.device}"
        assert gpu_out.shape == (2, 14), f"Expected shape (2, 14), got {tuple(gpu_out.shape)}"


if __name__ == "__main__":
    test_text_token_round_trip()
    test_greedy_determinism_and_cropping()
    test_temperature_and_top_k_batch()
    test_early_stopping_and_gpu()
    print("All tests passed!")
