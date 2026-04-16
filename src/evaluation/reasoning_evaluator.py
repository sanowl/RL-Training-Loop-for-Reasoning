"""
Evaluation utilities for reasoning RL experiments.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from src.rewards.composite_reward import CompositeRewardFunction
from src.training.config import EvaluationConfig


@dataclass
class EvaluationRecord:
    question: str
    prompt: str
    prediction: str
    ground_truth: str
    total_reward: float
    correctness_reward: float
    step_reward: float
    efficiency_penalty: float
    response_tokens: int


@dataclass
class EvaluationSummary:
    num_examples: int
    accuracy: float
    avg_total_reward: float
    avg_correctness_reward: float
    avg_step_reward: float
    avg_efficiency_penalty: float
    avg_response_tokens: float
    records: list[EvaluationRecord] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_reasoning_policy(
    model: Any,
    tokenizer: Any,
    dataset: list[dict],
    reward_fn: CompositeRewardFunction,
    config: EvaluationConfig,
) -> EvaluationSummary:
    """Runs deterministic or sampled evaluation and aggregates metrics."""
    device = next(model.parameters()).device
    records: list[EvaluationRecord] = []

    was_training = model.training
    model.eval()
    for batch_start in range(0, len(dataset), config.batch_size):
        batch = dataset[batch_start:batch_start + config.batch_size]
        prompts = [example["prompt"] for example in batch]
        tokenized = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        input_ids = tokenized["input_ids"].to(device)
        attention_mask = tokenized["attention_mask"].to(device)
        input_length = input_ids.shape[1]

        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=config.max_new_tokens,
                do_sample=config.temperature > 0.0,
                temperature=max(config.temperature, 1e-5),
                top_p=config.top_p,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        for row_idx, output_ids in enumerate(outputs):
            response_ids = output_ids[input_length:].tolist()
            prediction = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
            reward = reward_fn.compute(
                prediction=prediction,
                ground_truth=batch[row_idx]["answer"],
                tokens_used=len(response_ids),
                reference_steps=batch[row_idx]["reference_steps"],
            )
            records.append(
                EvaluationRecord(
                    question=batch[row_idx]["question"],
                    prompt=batch[row_idx]["prompt"],
                    prediction=prediction,
                    ground_truth=batch[row_idx]["answer"],
                    total_reward=reward.total_reward,
                    correctness_reward=reward.correctness_reward,
                    step_reward=reward.step_reward,
                    efficiency_penalty=reward.efficiency_penalty,
                    response_tokens=len(response_ids),
                )
            )

    if was_training:
        model.train()

    num_examples = len(records)
    accuracy = sum(record.correctness_reward for record in records) / max(num_examples, 1)
    avg_total_reward = sum(record.total_reward for record in records) / max(num_examples, 1)
    avg_correctness = sum(record.correctness_reward for record in records) / max(num_examples, 1)
    avg_step_reward = sum(record.step_reward for record in records) / max(num_examples, 1)
    avg_efficiency = sum(record.efficiency_penalty for record in records) / max(num_examples, 1)
    avg_tokens = sum(record.response_tokens for record in records) / max(num_examples, 1)

    return EvaluationSummary(
        num_examples=num_examples,
        accuracy=accuracy,
        avg_total_reward=avg_total_reward,
        avg_correctness_reward=avg_correctness,
        avg_step_reward=avg_step_reward,
        avg_efficiency_penalty=avg_efficiency,
        avg_response_tokens=avg_tokens,
        records=records if config.save_predictions else [],
    )


def save_evaluation_summary(summary: EvaluationSummary, path: str | Path) -> None:
    """Writes evaluation metrics and optional predictions to JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary.to_dict(), indent=2))
