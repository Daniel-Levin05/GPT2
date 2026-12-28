import torch
import torch.nn as nn

class GPTEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, context_length: int,
                 use_pos_emb: bool = True) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        # use_pos_emb=False when RoPE is on (Portfolio 1): no learned position table at all
        self.use_pos_emb = use_pos_emb
        if use_pos_emb:
            self.position_embedding = nn.Embedding(context_length, d_model)
        self.context_length = context_length

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.size(1) > self.context_length:
            raise ValueError(f"Input sequence length {input_ids.size(1)} exceeds context length {self.context_length}.")
        token_embeds = self.token_embedding(input_ids)
        if not self.use_pos_emb:
            return token_embeds
        steps = torch.arange(input_ids.size(1), device=input_ids.device)
        position_embeds = self.position_embedding(steps)
        return token_embeds + position_embeds

