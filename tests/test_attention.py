import torch
from attention import MultiHeadAttention
from dataset import create_dataloader_v1
from embeddings import GPTEmbedding



def test_multihead_attention_init_and_shapes():
    d_in = 64
    d_out = 64
    context_length = 16
    dropout = 0.1
    num_heads = 4
    mha = MultiHeadAttention(d_in, d_out, context_length, dropout, num_heads)
    assert mha.head_dim == d_out // num_heads, f"Expected head_dim to be {d_out // num_heads}, but got {mha.head_dim}"
    assert mha.mask.shape == (context_length, context_length), f"Expected mask shape to be {(context_length, context_length)}, but got {mha.mask.shape}"
    assert mha.out_proj.weight.shape == (d_out, d_out), f"Expected out_proj weight shape to be {(d_out, d_out)}, but got {mha.out_proj.weight.shape}"   
    mask = torch.as_tensor(mha.mask)
    assert mask[0, 1] == 1, f"Expected mask[0, 1] to be 1 (upper triangular), but got {mask[0, 1]}"
    assert mask[1, 0] == 0, f"Expected mask[1, 0] to be 0 (lower triangular), but got {mask[1, 0]}"
    assert torch.all(torch.diag(mask) == 0), "Expected main diagonal of mask to be 0"

def test_ValueError_on_invalid_num_heads():
    d_in = 64
    d_out = 64  # Not divisible by num_heads
    context_length = 5
    dropout = 0.1
    num_heads = 5
    try:
        mha = MultiHeadAttention(d_in, d_out, context_length, dropout, num_heads)
        assert False, "Expected ValueError due to d_out not being divisible by num_heads"
    except ValueError as e:
        assert str(e) == f"d_out ({d_out}) must be divisible by num_heads ({num_heads})", f"Unexpected error message: {str(e)}"


def test_registered_buffer_and_qkv_bias():
    d_in = 32
    d_out = 32
    context_length = 10
    dropout = 0.1
    num_heads = 4
    qkv_bias = False
    mha = MultiHeadAttention(d_in, d_out, context_length, dropout, num_heads, qkv_bias=qkv_bias)
    
    # Check if the mask is registered as a buffer
    assert "mask" in dict(mha.named_buffers()), "Expected 'mask' to be registered as a buffer"
    assert "mask" not in dict(mha.named_parameters()), "Expected 'mask' not to be registered as a parameter"
    
    # Check if the linear layers have the correct bias setting
    assert mha.W_query.bias is None, "Expected W_query to have no bias"
    assert mha.W_key.bias is None, "Expected W_key to have no bias"
    assert mha.W_value.bias is None, "Expected W_value to have no bias"

    mha_with_bias = MultiHeadAttention(d_in, d_out, context_length, dropout, num_heads, qkv_bias=True)
    assert mha_with_bias.W_query.bias is not None, "Expected W_query to have bias"
    assert mha_with_bias.W_key.bias is not None, "Expected W_key to have bias"
    assert mha_with_bias.W_value.bias is not None, "Expected W_value to have bias"

def test_forward():
    mha = MultiHeadAttention(d_in=64, d_out=64, context_length=16, dropout=0.1, num_heads=4)
    out = mha(torch.rand(2,10,64))
    assert out.shape == (2, 10, 64), f"Expected output shape to be (2, 10, 64), but got {out.shape}"
    assert out.dtype == torch.float32, f"Expected output dtype to be torch.float32, but got {out.dtype}"

    mha = MultiHeadAttention(d_in=32, d_out=64, context_length=16, dropout=0.1, num_heads=4)
    out = mha(torch.rand(2,10,32))
    assert out.shape == (2, 10, 64), f"Expected output shape to be (2, 10, 64), but got {out.shape}"
    assert torch.isfinite(out).all(), f"Expected all output values to be finite, but got non-finite values in the output"
    
    try:
        out = mha(torch.rand(2,17,32))
        assert False, "Expected ValueError due to input context length exceeding maximum context length"
    except ValueError as e:
        assert str(e) == f"Input context length (17) exceeds maximum context length (16)", f"Unexpected error message: {str(e)}"


def test_causal_no_future_leakage():
    mha = MultiHeadAttention(d_in=32, d_out=32, context_length=16, dropout=0.1, num_heads=4)
    mha.eval()
    with torch.no_grad():
        x = torch.rand(1,8,32)
        out1 = mha(x)
        x_perturbed = x.clone()
        x_perturbed[:, 4:, :] += 100
        out2 = mha(x_perturbed)

        assert torch.allclose(out1[: , :4, :], out2[: , :4, :], atol=1e-6), f"Expected outputs for the first 4 tokens to be the same, but got differences: {out1[: , :4, :] - out2[: , :4, :]}"
        assert not torch.allclose(out1[: ,4:, :], out2[: ,4:, :], atol=1e-6), f"out2 should be different from out1 for the last 4 tokens due to perturbation, but they are too similar: {out1[: ,4:, :] - out2[: ,4:, :]}"

def test_train_vs_eval_dropout():
    mha = MultiHeadAttention(d_in=32, d_out=32, context_length=16, dropout=0.5, num_heads=4)
    mha.eval()
    x = torch.rand(2,8,32)
    out1 = mha(x)
    out2 = mha(x)
    assert torch.equal(out1, out2), f"Expected outputs to be the same in eval mode, but got differences: {out1 - out2}"

    mha.train()
    x = torch.rand(2,8,32)
    out1 = mha(x)
    out2 = mha(x)
    assert not torch.equal(out1, out2), f"Expected outputs to be different in train mode due to dropout, but got the same outputs: {out1 - out2}"
        

def test_device_compatibility():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mha = MultiHeadAttention(d_in=32, d_out=32, context_length=16, dropout=0.1, num_heads=4).to(device)
    x = torch.rand(2, 8, 32).to(device)
    out = mha(x)
    assert out.device.type == device.type, f"Expected output device type to be {device.type}, but got {out.device.type}"
    assert mha.mask.device.type == device.type, f"Expected mask device type to be {device.type}, but got {mha.mask.device.type}"

def test_end_to_end_pipeline():
    SAMPLE_TEXT = (
    "This is a test string for the dataset. It should be long enough to "
    "create multiple sequences of tokens. Let's see how it works with the "
    "tokenizer and the DataLoader."*5)
    dataloader = create_dataloader_v1(
        SAMPLE_TEXT, batch_size=2, max_length=16, stride=8, shuffle=False
    )
    inputs, _ = next(iter(dataloader))
    emb = GPTEmbedding(vocab_size=50257, d_model=64, context_length=16)
    inputs_emb = emb(inputs)
    mha = MultiHeadAttention(d_in=64, d_out=64, context_length=16, dropout=0.1, num_heads=4)
    out = mha(inputs_emb)
    assert out.shape == (2, 16, 64), f"Expected output shape to be (2, 16, 64), but got {out.shape}"
    assert torch.isfinite(out).all(), f"Expected all output values to be finite, but got non-finite values in the output"

if __name__ == "__main__":
    test_multihead_attention_init_and_shapes()
    test_ValueError_on_invalid_num_heads()
    test_registered_buffer_and_qkv_bias()
    test_forward()
    test_causal_no_future_leakage()
    test_train_vs_eval_dropout()
    test_device_compatibility()
    test_end_to_end_pipeline()
    print("All tests passed!")