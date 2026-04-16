import torch

from src.training.grpo_trainer import (
    compute_group_advantages,
    sequence_kl_from_logits,
    sequence_logprobs_from_logits,
)


def test_group_advantages_normalize_per_prompt_group():
    rewards = torch.tensor([1.0, 3.0, 2.0, 2.0])
    advantages = compute_group_advantages(rewards, group_size=2)
    assert torch.allclose(advantages[:2].mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(advantages[2:], torch.tensor([0.0, 0.0]), atol=1e-6)


def test_sequence_logprobs_only_count_response_tokens():
    logits = torch.tensor(
        [
            [
                [0.0, 2.0, 0.0],
                [0.0, 0.0, 2.0],
                [2.0, 0.0, 0.0],
            ]
        ]
    )
    input_ids = torch.tensor([[0, 1, 2, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 1]])
    response_mask = torch.tensor([[0, 0, 1, 1]])

    logprobs = sequence_logprobs_from_logits(
        logits=logits,
        input_ids=input_ids,
        attention_mask=attention_mask,
        response_mask=response_mask,
    )
    assert logprobs.shape == (1,)
    assert logprobs.item() < 0.0


def test_sequence_kl_is_zero_for_identical_logits():
    logits = torch.zeros(1, 3, 4)
    attention_mask = torch.tensor([[1, 1, 1, 1]])
    response_mask = torch.tensor([[0, 1, 1, 1]])

    kl = sequence_kl_from_logits(
        policy_logits=logits,
        reference_logits=logits,
        attention_mask=attention_mask,
        response_mask=response_mask,
    )
    assert torch.allclose(kl, torch.zeros_like(kl))
