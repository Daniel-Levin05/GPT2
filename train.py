from pathlib import Path
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

from generate import generate, text_to_token_ids, token_ids_to_text
from gpt import GPTModel


def calc_loss_batch(
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        model: nn.Module,
        device: torch.device,
        ) -> torch.Tensor:
    
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    scores = model(input_batch)
    flatten_scores = scores.flatten(0, 1)
    flatten_target = target_batch.flatten()
    return F.cross_entropy(flatten_scores, flatten_target)


def calc_loss_loader(
        data_loader,
        model: nn.Module,
        device: torch.device,
        num_batches: int | None = None
        ) -> float:

    if len(data_loader) == 0:
        return float("nan")

    if num_batches is None:
        loop = len(data_loader)
    else:
        loop = min(num_batches, len(data_loader))

    if loop == 0:
        return float("nan")

    err_sum = 0.0
    for batch_idx, (input_batch, target_batch) in enumerate(data_loader):
        if batch_idx >= loop:
            break
        batch_err = calc_loss_batch(input_batch, target_batch, model, device)
        err_sum += batch_err.item()

    return err_sum / loop


def _eval_train_val(
        model: nn.Module,
        train_loader,
        val_loader,
        device: torch.device,
        eval_iter: int,
        ) -> tuple[float, float]:
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            tr_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
            va_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    finally:
        if was_training:
            model.train()
    return tr_loss, va_loss


def train_model_simple(
    model: GPTModel,
    train_loader,
    val_loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
    start_context: str,
    tokenizer,
) -> tuple[list[float], list[float], list[int]]:
    train_losses: list[float] = []
    val_losses: list[float] = []
    track_tokens_seen: list[int] = []

    tokens_seen = 0
    global_step = -1

    model = model.to(device)
    context_size = model.emb.position_embedding.weight.shape[0]

    for epoch in range(num_epochs):
        model.train()
        for input_idx, target_idx in train_loader:
            optimizer.zero_grad()
            err = calc_loss_batch(input_idx, target_idx, model, device)
            err.backward()
            optimizer.step()

            tokens_seen += input_idx.numel()
            global_step += 1

            if global_step % eval_freq == 0:
                tr_loss, va_loss = _eval_train_val(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(tr_loss)
                val_losses.append(va_loss)
                track_tokens_seen.append(tokens_seen)
                print(
                    f"Epoch {epoch + 1}/{num_epochs} | Step {global_step:06d} | "
                    f"Train loss: {tr_loss:.3f} | Val loss: {va_loss:.3f}"
                )

        prompt_ids = text_to_token_ids(start_context, tokenizer).to(device)
        generated_ids = generate(
            model=model,
            idx=prompt_ids,
            max_new_tokens=50,
            context_size=context_size,
        )
        sample_text = token_ids_to_text(generated_ids, tokenizer).replace("\n", " ")
        print(f"Sample after epoch {epoch + 1}: {sample_text}")

    return train_losses, val_losses, track_tokens_seen


if __name__ == "__main__":
    import tiktoken

    from config import GPT_CONFIG_124M
    from dataset import create_dataloader_v1

    data_path = Path("the-verdict.txt")
    if not data_path.exists():
        source_url = (
            "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/"
            "main/ch02/01_main-chapter-code/the-verdict.txt"
        )
        urllib.request.urlretrieve(source_url, data_path)

    raw_text = data_path.read_text(encoding="utf-8")
    split_idx = int(0.9 * len(raw_text))
    train_text = raw_text[:split_idx]
    val_text = raw_text[split_idx:]

    torch.manual_seed(123)
    train_loader = create_dataloader_v1(
        train_text,
        batch_size=2,
        max_length=256,
        stride=256,
        shuffle=True,
        drop_last=True,
    )
    val_loader = create_dataloader_v1(
        val_text,
        batch_size=2,
        max_length=256,
        stride=256,
        shuffle=False,
        drop_last=False,
    )

    cfg = GPT_CONFIG_124M.copy()
    cfg["context_length"] = 256

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPTModel(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.1)
    tokenizer = tiktoken.get_encoding("gpt2")

    train_model_simple(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=10,
        eval_freq=5,
        eval_iter=5,
        start_context="Every effort moves you",
        tokenizer=tokenizer,
    )


