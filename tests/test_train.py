import math

import torch
from torch.utils.data import DataLoader, TensorDataset

import gpt
from train import calc_loss_batch, calc_loss_loader, train_model_simple

SMALL_CFG = {
    "vocab_size": 256,
    "context_length": 16,
    "emb_dim": 64,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": True,
}


class ByteTokenizer:
    """Minimal byte-level tokenizer (IDs in 0..255) compatible with SMALL_CFG."""

    def encode(self, text: str, allowed_special=None) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        return bytes(token_ids).decode("utf-8", errors="replace")


def test_calc_loss_batch_and_initial_loss():
    torch.manual_seed(42)
    device = torch.device("cpu")
    model = gpt.GPTModel(SMALL_CFG).to(device)
    model.train()

    batch_size = 2
    seq_len = SMALL_CFG["context_length"]
    vocab_size = SMALL_CFG["vocab_size"]

    input_batch = torch.randint(0, vocab_size, (batch_size, seq_len))
    target_batch = torch.randint(0, vocab_size, (batch_size, seq_len))

    loss = calc_loss_batch(input_batch, target_batch, model, device)

    assert isinstance(loss, torch.Tensor), f"Expected torch.Tensor, got {type(loss)}"
    assert loss.ndim == 0, f"Expected scalar tensor (ndim == 0), got shape {tuple(loss.shape)}"

    expected_init_loss = math.log(vocab_size)  # ln(256) ≈ 5.545
    assert abs(loss.item() - expected_init_loss) < 1.0, (
        f"Expected initial loss near ln({vocab_size}) ≈ {expected_init_loss:.2f}, got {loss.item():.3f}"
    )

    model.zero_grad()
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    non_none_grads = [g for g in grads if g is not None]
    assert len(non_none_grads) == len(grads), "Expected non-None gradients for all trainable parameters."
    assert any(g.abs().sum().item() > 0 for g in non_none_grads), "Expected non-zero gradients after backward()."


def test_calc_loss_loader_and_edge_cases():
    torch.manual_seed(42)
    device = torch.device("cpu")
    model = gpt.GPTModel(SMALL_CFG).to(device)
    model.eval()

    num_samples = 8
    batch_size = 2  # 4 batches total
    seq_len = SMALL_CFG["context_length"]
    vocab_size = SMALL_CFG["vocab_size"]

    inputs = torch.randint(0, vocab_size, (num_samples, seq_len))
    targets = torch.randint(0, vocab_size, (num_samples, seq_len))
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        loss_all = calc_loss_loader(loader, model, device)
        loss_2 = calc_loss_loader(loader, model, device, num_batches=2)
        loss_over = calc_loss_loader(loader, model, device, num_batches=10)

        # Manually compute average over first 2 batches to verify num_batches slicing
        batches = list(loader)
        expected_2 = (
            calc_loss_batch(batches[0][0], batches[0][1], model, device).item()
            + calc_loss_batch(batches[1][0], batches[1][1], model, device).item()
        ) / 2.0

    assert type(loss_all) is float and not math.isnan(loss_all), f"Expected finite float, got {loss_all!r}"
    assert type(loss_2) is float and math.isclose(loss_2, expected_2, rel_tol=1e-5), (
        f"num_batches=2 mismatch: expected {expected_2:.6f}, got {loss_2:.6f}"
    )
    assert type(loss_over) is float and math.isclose(loss_over, loss_all, rel_tol=1e-5), (
        f"num_batches > len(loader) should match full loader: {loss_over:.6f} vs {loss_all:.6f}"
    )

    empty_list_res = calc_loss_loader([], model, device)
    assert type(empty_list_res) is float and math.isnan(empty_list_res), (
        f"Expected float('nan') for empty list, got {empty_list_res!r}"
    )

    empty_loader = DataLoader(
        TensorDataset(torch.empty(0, seq_len, dtype=torch.long), torch.empty(0, seq_len, dtype=torch.long)),
        batch_size=batch_size,
    )
    empty_loader_res = calc_loss_loader(empty_loader, model, device)
    assert type(empty_loader_res) is float and math.isnan(empty_loader_res), (
        f"Expected float('nan') for empty DataLoader, got {empty_loader_res!r}"
    )


def test_train_model_simple_overfit_smoke():
    torch.manual_seed(42)
    device = torch.device("cpu")
    model = gpt.GPTModel(SMALL_CFG).to(device)

    seq_len = SMALL_CFG["context_length"]
    vocab_size = SMALL_CFG["vocab_size"]

    # 3 fixed batches (6 samples total, batch_size=2)
    inputs = torch.randint(0, vocab_size, (6, seq_len))
    targets = torch.roll(inputs, shifts=-1, dims=1)
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=2, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    tokenizer = ByteTokenizer()

    train_losses, val_losses, track_tokens_seen = train_model_simple(
        model=model,
        train_loader=loader,
        val_loader=loader,
        optimizer=optimizer,
        device=device,
        num_epochs=3,
        eval_freq=1,
        eval_iter=2,
        start_context="Hello world",
        tokenizer=tokenizer,
    )

    assert len(train_losses) > 0, "Expected at least one evaluation point."
    assert len(train_losses) == len(val_losses) == len(track_tokens_seen), (
        f"Mismatched tracking lengths: {len(train_losses)}, {len(val_losses)}, {len(track_tokens_seen)}"
    )
    assert all(b > a for a, b in zip(track_tokens_seen, track_tokens_seen[1:])), (
        f"track_tokens_seen should be strictly increasing, got {track_tokens_seen}"
    )
    assert train_losses[-1] < train_losses[0], (
        f"Expected train loss to decrease: start={train_losses[0]:.3f}, end={train_losses[-1]:.3f}"
    )
    assert model.training, "Expected model to remain in training mode after train_model_simple."
    assert all(torch.isfinite(p).all() for p in model.parameters()), (
        "Model parameters contain non-finite values after training."
    )


if __name__ == "__main__":
    test_calc_loss_batch_and_initial_loss()
    test_calc_loss_loader_and_edge_cases()
    test_train_model_simple_overfit_smoke()
    print("All train tests passed!")
