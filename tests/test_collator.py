import torch

from src.data.collator import MultiTrajectoryCollator


class DummyTokenizer:
    pad_token_id = 0


def test_collator_builds_response_mask_after_prompt():
    collator = MultiTrajectoryCollator(tokenizer=DummyTokenizer(), max_length=8)
    batch = collator(
        [
            {
                "input_ids": [10, 11, 20, 21],
                "attention_mask": [1, 1, 1, 1],
                "prompt_length": 2,
            },
            {
                "input_ids": [30, 31, 32, 40],
                "attention_mask": [1, 1, 1, 1],
                "prompt_length": 3,
            },
        ]
    )
    expected = torch.tensor(
        [
            [0, 0, 1, 1],
            [0, 0, 0, 1],
        ]
    )
    assert torch.equal(batch["response_mask"], expected)
