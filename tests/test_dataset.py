import torch

from dataset import create_dataloader_v1

SAMPLE_TEXT = (
    "This is a test string for the dataset. It should be long enough to "
    "create multiple sequences of tokens. Let's see how it works with the "
    "tokenizer and the DataLoader."
)


def test_dataloader_shapes_and_types():
    dataloader = create_dataloader_v1(
        SAMPLE_TEXT, batch_size=2, max_length=4, stride=4, shuffle=False
    )
    inputs, targets = next(iter(dataloader))
    assert inputs.shape == (2, 4), f"Expected input shape (2, 4), but got {inputs.shape}"
    assert targets.shape == (2, 4), f"Expected target shape (2, 4), but got {targets.shape}"
    assert inputs.dtype == torch.long, f"Expected input dtype torch.long, but got {inputs.dtype}"
    assert targets.dtype == torch.long, f"Expected target dtype torch.long, but got {targets.dtype}"


def test_target_shift():
    dataloader = create_dataloader_v1(
        SAMPLE_TEXT, batch_size=2, max_length=4, stride=4, shuffle=False
    )
    inputs, targets = next(iter(dataloader))
    assert torch.equal(inputs[:, 1:], targets[:, :-1]), (
        "Inputs and targets are not aligned correctly."
    )


def test_overlap_and_eot_token():
    txt_with_eot = (
        "This is <|endoftext|> a test string for the dataset. It should be "
        "long enough to create multiple sequences of tokens. Let's see how it "
        "works with the tokenizer and the DataLoader."
    )
    dataloader = create_dataloader_v1(
        txt_with_eot, batch_size=2, max_length=4, stride=1, shuffle=False
    )
    inputs, _ = next(iter(dataloader))
    assert inputs[1, 0] == inputs[0, 1], "Inputs are not overlapping correctly across windows."
    assert (inputs == 50256).any(), "Special token <|endoftext|> (50256) not found in inputs."

def test_full_iteration_with_shuffle():
    dataloader = create_dataloader_v1(
        SAMPLE_TEXT, batch_size=2, max_length=4, stride=4, shuffle=True, drop_last=False
    )
    for inputs, targets in dataloader:
        assert inputs.shape[1] == 4 and targets.shape[1] == 4

if __name__ == "__main__":
    test_dataloader_shapes_and_types()
    test_target_shift()
    test_overlap_and_eot_token()
    test_full_iteration_with_shuffle()
    print("All tests passed!")