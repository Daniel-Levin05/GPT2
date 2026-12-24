import torch
import torch.nn as nn
import embeddings
import transformer
import layers

class GPTModel(nn.Module):

    def __init__(self, cfg: dict):
        super().__init__()
        # Token + positional embeddings: maps token IDs to dense vectors
        self.emb = embeddings.GPTEmbedding(vocab_size= cfg["vocab_size"],d_model= cfg["emb_dim"],
                                       context_length= cfg["context_length"])
        # Dropout applied to the combined embeddings
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        # Stack of n_layers sequential Transformer blocks
        self.trf_blocks = nn.Sequential(*[transformer.TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        # Final LayerNorm after the last Transformer block (Pre-LN architecture)
        self.final_norm = layers.LayerNorm(cfg["emb_dim"])
        # Language modeling head: projects embeddings to vocabulary logits (no bias)
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        # in_idx: (batch_size, seq_len) -> x: (batch_size, seq_len, emb_dim)
        x = self.emb(in_idx)
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        # Project to logits: (batch_size, seq_len, vocab_size)
        x = self.out_head(x)

        return x
    



