"""
Variable-length batch collation for multi-trajectory GRPO training.
Uses left-padding (standard for causal LMs).
"""
import torch
from dataclasses import dataclass
from typing import Any


@dataclass
class MultiTrajectoryCollator:
    """
    Collates batches of (prompt, N trajectories) for GRPO.

    Left-pads sequences to the longest in the batch.
    The response_mask marks exactly which token positions are response
    tokens (not prompt, not padding) — only those feed into the loss.

    Args:
        tokenizer: HuggingFace tokenizer with pad_token set.
        max_length: Hard cap on total sequence length (prompt + response).
        num_trajectories: N, number of trajectories per prompt.
    """

    tokenizer: Any
    max_length: int = 1024
    num_trajectories: int = 4

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        """
        Args:
            features: List of dicts with keys:
                'input_ids'      – list[int], prompt + response token ids
                'attention_mask' – list[int]
                'prompt_length'  – int, number of prompt tokens (for mask)
                'reward'         – float (optional)
        Returns:
            Dict of batched tensors, shape [B, seq_len].
        """
        input_ids_list = [f["input_ids"] for f in features]
        attn_mask_list = [f["attention_mask"] for f in features]
        prompt_lengths = [f.get("prompt_length", 0) for f in features]

        input_ids = self.pad_to_max(
            input_ids_list,
            padding_value=self.tokenizer.pad_token_id,
            left_pad=True,
        )
        attention_mask = self.pad_to_max(
            attn_mask_list,
            padding_value=0,
            left_pad=True,
        )

        # Build response mask: 1 where token is part of the response
        seq_len = input_ids.shape[1]
        response_mask = torch.zeros_like(input_ids)
        for i, (ids, pl) in enumerate(zip(input_ids_list, prompt_lengths)):
            # After left-padding, response tokens start at:
            # pad_prefix_len + prompt_length
            pad_len = seq_len - len(ids)
            response_start = pad_len + pl
            response_mask[i, response_start:] = 1

        batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "response_mask": response_mask,
        }

        if "reward" in features[0]:
            batch["rewards"] = torch.tensor(
                [f["reward"] for f in features], dtype=torch.float32
            )

        return batch

    def pad_to_max(
        self,
        sequences: list[list[int]],
        padding_value: int,
        left_pad: bool = True,
    ) -> torch.Tensor:
        """Left- or right-pads sequences to uniform length within the batch."""
        max_len = min(max(len(s) for s in sequences), self.max_length)
        padded = []
        for seq in sequences:
            seq = seq[-max_len:]  # truncate to max_length from the right
            pad_len = max_len - len(seq)
            if left_pad:
                padded.append([padding_value] * pad_len + list(seq))
            else:
                padded.append(list(seq) + [padding_value] * pad_len)
        return torch.tensor(padded, dtype=torch.long)
