import torch

from dataset import create_dataloader_v1
from embeddings import GPTEmbedding


def test_embedding_shapes_and_dtype():
    vocab_size, d_model, context_length = 50257, 768, 1024
    emb = GPTEmbedding(vocab_size, d_model, context_length)
    input_ids = torch.randint(0, vocab_size, (8, 100), dtype=torch.long)

    out = emb(input_ids)
    assert out.shape == (8, 100, 768), f"Expected (8, 100, 768), got {out.shape}"
    assert out.dtype == torch.float32, f"Expected torch.float32, got {out.dtype}"


def test_positional_effect_and_broadcasting():
    emb = GPTEmbedding(vocab_size=20, d_model=16, context_length=10)
    input_ids = torch.tensor([[5, 5], [5, 5]], dtype=torch.long)

    out = emb(input_ids)
    assert not torch.allclose(out[0, 0], out[0, 1]), "Same token at different positions should differ."
    assert torch.equal(out[0], out[1]), "Identical sequences in batch should produce identical embeddings."


def test_dataloader_integration_and_context_limit():
    sample_text = "This is a simple sample text to verify integration with embeddings. " * 5
    dataloader = create_dataloader_v1(
        sample_text, batch_size=2, max_length=8, stride=8, shuffle=False
    )
    inputs, _ = next(iter(dataloader))

    emb = GPTEmbedding(vocab_size=50257, d_model=64, context_length=16)
    out = emb(inputs)
    assert out.shape == (2, 8, 64), f"Expected (2, 8, 64), got {out.shape}"

    too_long = torch.randint(0, 50257, (2, 17), dtype=torch.long)
    try:
        emb(too_long)
        assert False, "Expected ValueError when sequence length exceeds context_length."
    except ValueError:
        pass


if __name__ == "__main__":
    test_embedding_shapes_and_dtype()
    test_positional_effect_and_broadcasting()
    test_dataloader_integration_and_context_limit()
    print("All embedding tests passed!")