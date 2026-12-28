import torch
import torch.nn as nn

def text_to_token_ids(text: str, tokenizer) -> torch.Tensor:
    # Encode text (allowing the special <|endoftext|> token) and add batch dim -> (1, seq_len)
    token_ids = tokenizer.encode(text, allowed_special= {"<|endoftext|>"})
    batched = torch.tensor(token_ids, dtype= torch.long).unsqueeze(0)
    return batched

def token_ids_to_text(token_ids: torch.Tensor, tokenizer) -> str:
    # Ensure input is a single batched sequence of shape (1, seq_len)
    if token_ids.ndim != 2 or token_ids.size(0) != 1:
        raise ValueError(f"Expected a 2D tensor with batch size 1, got shape {tuple(token_ids.shape)}")
    # Remove batch dim and decode token IDs back to string
    flat_list = token_ids.squeeze(0).tolist()
    txt = tokenizer.decode(flat_list)
    return txt

def generate(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    eos_id: int | None = None,
) -> torch.Tensor:
    # Validate sampling parameters
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if top_k is not None and top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {top_k}")

    # Switch to eval mode for inference and restore original mode even on error
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for _ in range(max_new_tokens):
                # Crop sequence to the model's maximum context window
                idx_in = idx[:, -context_size:]
                logits = model(idx_in)
                # Take logits of the last time step: (batch_size, vocab_size)
                last_vecs = logits[:, -1, :]

                if temperature > 0.0:
                    # Optional top-k filtering: mask out logits below the k-th largest value
                    if top_k is not None:
                        k = min(top_k, last_vecs.size(-1))
                        top_vals, _ = torch.topk(last_vecs, k=k, dim=-1)
                        threshold = top_vals[:, -1:]
                        last_vecs = last_vecs.masked_fill(last_vecs < threshold, float("-inf"))

                    # Scale logits by temperature, convert to probabilities, and sample next token
                    probs = torch.softmax(last_vecs / temperature, dim=-1)
                    next_tokens = torch.multinomial(probs, num_samples=1)
                else:
                    # Greedy decoding: deterministically pick the highest-logit token
                    next_tokens = torch.argmax(last_vecs, dim=-1, keepdim=True)

                # Stop early before appending if all sequences emitted the end-of-sequence token
                if eos_id is not None and (next_tokens == eos_id).all():
                    break

                # Append predicted token to the running sequence
                idx = torch.cat((idx, next_tokens), dim=-1)
    finally:
        if was_training:
            model.train()

    return idx



        


    
    
    
 

