"""
Minimal GRPO-style trainer for multi-trajectory reasoning RL.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from src.data.collator import MultiTrajectoryCollator
from src.rewards.composite_reward import CompositeRewardFunction, RewardOutput

if TYPE_CHECKING:
    from src.training.config import GenerationConfig, TrainerConfig


@dataclass
class TrajectorySample:
    prompt_index: int
    prompt: str
    question: str
    ground_truth: str
    reference_steps: list[str]
    prompt_ids: list[int]
    response_ids: list[int]
    response_text: str
    reward: RewardOutput


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Normalizes rewards inside each prompt group for GRPO."""
    if rewards.numel() == 0:
        return rewards
    if rewards.numel() % group_size != 0:
        raise ValueError("Number of rewards must be divisible by group_size")

    grouped = rewards.view(-1, group_size)
    means = grouped.mean(dim=1, keepdim=True)
    stds = grouped.std(dim=1, keepdim=True, unbiased=False)
    advantages = (grouped - means) / (stds + eps)
    return advantages.view(-1)


def sequence_logprobs_from_logits(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Computes mean response-token log-probability for each sequence.
    """
    shifted_logits, token_mask = _align_logits_with_mask(
        logits=logits,
        attention_mask=attention_mask,
        response_mask=response_mask,
    )
    shifted_labels = input_ids[:, 1:1 + shifted_logits.size(1)]

    log_probs = F.log_softmax(shifted_logits, dim=-1)
    token_log_probs = log_probs.gather(
        dim=-1,
        index=shifted_labels.unsqueeze(-1),
    ).squeeze(-1)

    lengths = token_mask.sum(dim=-1).clamp_min(1.0)
    return (token_log_probs * token_mask).sum(dim=-1) / lengths


def sequence_kl_from_logits(
    policy_logits: torch.Tensor,
    reference_logits: torch.Tensor,
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Computes mean response-token KL(reference || policy) for each sequence.
    """
    shifted_policy, token_mask = _align_logits_with_mask(
        logits=policy_logits,
        attention_mask=attention_mask,
        response_mask=response_mask,
    )
    shifted_reference, _ = _align_logits_with_mask(
        logits=reference_logits,
        attention_mask=attention_mask,
        response_mask=response_mask,
    )

    policy_log_probs = F.log_softmax(shifted_policy, dim=-1)
    reference_log_probs = F.log_softmax(shifted_reference, dim=-1)
    reference_probs = reference_log_probs.exp()

    token_kl = (reference_probs * (reference_log_probs - policy_log_probs)).sum(dim=-1)
    lengths = token_mask.sum(dim=-1).clamp_min(1.0)
    return (token_kl * token_mask).sum(dim=-1) / lengths


def _align_logits_with_mask(
    logits: torch.Tensor,
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Aligns logits and masks for either full-length or already-shifted logits.
    """
    if logits.size(1) == attention_mask.size(1):
        shifted_logits = logits[:, :-1, :]
        token_mask = (attention_mask[:, 1:] * response_mask[:, 1:]).float()
        return shifted_logits, token_mask

    if logits.size(1) == attention_mask.size(1) - 1:
        shifted_logits = logits
        token_mask = (attention_mask[:, 1:] * response_mask[:, 1:]).float()
        return shifted_logits, token_mask

    raise ValueError(
        "Logits sequence length must equal input length or input length minus one"
    )


class GRPOTrainer:
    """Samples N trajectories per prompt and optimizes normalized rewards."""

    def __init__(
        self,
        model: Any,
        reference_model: Any,
        tokenizer: Any,
        reward_fn: CompositeRewardFunction,
        trainer_config: TrainerConfig,
        generation_config: GenerationConfig,
    ):
        self.model = model
        self.reference_model = reference_model
        self.tokenizer = tokenizer
        self.reward_fn = reward_fn
        self.config = trainer_config
        self.generation_config = generation_config
        self.device = next(model.parameters()).device
        self.collator = MultiTrajectoryCollator(
            tokenizer=tokenizer,
            max_length=trainer_config.max_prompt_length + generation_config.max_new_tokens,
            num_trajectories=trainer_config.num_trajectories,
        )
        self._rng = random.Random(trainer_config.seed)

        if getattr(self.model.config, "use_cache", None) is not None:
            self.model.config.use_cache = False
        if getattr(self.reference_model.config, "use_cache", None) is not None:
            self.reference_model.config.use_cache = False

    def train(
        self,
        train_examples: list[dict],
        eval_callback: Any | None = None,
    ) -> list[dict[str, float]]:
        """Runs the configured number of RL updates."""
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            betas=(self.config.adam_beta1, self.config.adam_beta2),
            weight_decay=self.config.weight_decay,
        )

        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        history: list[dict[str, float]] = []
        for step in range(1, self.config.total_updates + 1):
            prompt_batch = self._sample_prompt_batch(train_examples)
            metrics = self.train_step(prompt_batch, optimizer)
            metrics["step"] = float(step)
            history.append(metrics)

            if step % self.config.log_every == 0:
                self._log_metrics(step, metrics)

            if eval_callback is not None:
                eval_callback(step, self.model, self.tokenizer)

            if self.config.save_every and step % self.config.save_every == 0:
                self.save_checkpoint(output_dir / f"checkpoint-{step}")
                self._write_history(history, output_dir / "train_history.json")

        self._write_history(history, output_dir / "train_history.json")
        return history

    def train_step(
        self,
        prompt_batch: list[dict],
        optimizer: torch.optim.Optimizer,
    ) -> dict[str, float]:
        """Runs one GRPO-style update on a prompt batch."""
        trajectories = self.sample_trajectories(prompt_batch)
        rewards = torch.tensor(
            [trajectory.reward.total_reward for trajectory in trajectories],
            dtype=torch.float32,
            device=self.device,
        )
        advantages = compute_group_advantages(
            rewards,
            group_size=self.config.num_trajectories,
            eps=self.config.reward_epsilon,
        ).detach()

        features = [
            {
                "input_ids": trajectory.prompt_ids + trajectory.response_ids,
                "attention_mask": [1] * (len(trajectory.prompt_ids) + len(trajectory.response_ids)),
                "prompt_length": len(trajectory.prompt_ids),
                "reward": trajectory.reward.total_reward,
            }
            for trajectory in trajectories
        ]
        batch = self.collator(features)
        batch = {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }

        self.model.train()
        optimizer.zero_grad(set_to_none=True)

        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        with torch.no_grad():
            reference_outputs = self.reference_model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )

        seq_logprobs = sequence_logprobs_from_logits(
            outputs.logits,
            batch["input_ids"],
            batch["attention_mask"],
            batch["response_mask"],
        )
        seq_kl = sequence_kl_from_logits(
            outputs.logits,
            reference_outputs.logits,
            batch["attention_mask"],
            batch["response_mask"],
        )

        policy_loss = -(advantages * seq_logprobs).mean()
        kl_loss = self.config.kl_beta * seq_kl.mean()
        loss = policy_loss + kl_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
        optimizer.step()

        token_counts = [len(trajectory.response_ids) for trajectory in trajectories]
        correctness = [trajectory.reward.correctness_reward for trajectory in trajectories]
        step_rewards = [trajectory.reward.step_reward for trajectory in trajectories]
        efficiency = [trajectory.reward.efficiency_penalty for trajectory in trajectories]
        best_of_n = self._best_of_n(correctness, self.config.num_trajectories)

        return {
            "loss": float(loss.detach().cpu()),
            "policy_loss": float(policy_loss.detach().cpu()),
            "kl_loss": float(kl_loss.detach().cpu()),
            "mean_reward": float(rewards.mean().detach().cpu()),
            "mean_correctness_reward": sum(correctness) / len(correctness),
            "mean_step_reward": sum(step_rewards) / len(step_rewards),
            "mean_efficiency_penalty": sum(efficiency) / len(efficiency),
            "mean_response_tokens": sum(token_counts) / len(token_counts),
            "best_of_n_accuracy": best_of_n,
        }

    def sample_trajectories(self, prompt_batch: list[dict]) -> list[TrajectorySample]:
        """Generates multiple reasoning traces for each prompt and scores them."""
        prompts = [example["prompt"] for example in prompt_batch]
        tokenized = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_prompt_length,
        )
        input_ids = tokenized["input_ids"].to(self.device)
        attention_mask = tokenized["attention_mask"].to(self.device)
        input_length = input_ids.shape[1]

        repeated_input_ids = input_ids.repeat_interleave(self.config.num_trajectories, dim=0)
        repeated_attention_mask = attention_mask.repeat_interleave(
            self.config.num_trajectories,
            dim=0,
        )

        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            generated = self.model.generate(
                input_ids=repeated_input_ids,
                attention_mask=repeated_attention_mask,
                max_new_tokens=self.generation_config.max_new_tokens,
                do_sample=self.generation_config.do_sample,
                temperature=self.generation_config.temperature,
                top_p=self.generation_config.top_p,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        if was_training:
            self.model.train()

        trajectories: list[TrajectorySample] = []
        for row_idx, output_ids in enumerate(generated):
            prompt_index = row_idx // self.config.num_trajectories
            example = prompt_batch[prompt_index]
            prompt_ids = repeated_input_ids[row_idx][repeated_attention_mask[row_idx].bool()].tolist()
            response_ids = output_ids[input_length:].tolist()
            response_text = self.tokenizer.decode(response_ids, skip_special_tokens=True).strip()
            reward = self.reward_fn.compute(
                prediction=response_text,
                ground_truth=example["answer"],
                tokens_used=len(response_ids),
                reference_steps=example["reference_steps"],
            )
            trajectories.append(
                TrajectorySample(
                    prompt_index=prompt_index,
                    prompt=example["prompt"],
                    question=example["question"],
                    ground_truth=example["answer"],
                    reference_steps=example["reference_steps"],
                    prompt_ids=prompt_ids,
                    response_ids=response_ids,
                    response_text=response_text,
                    reward=reward,
                )
            )
        return trajectories

    def save_checkpoint(self, path: str | Path) -> None:
        """Saves the adapter/model weights and tokenizer."""
        checkpoint_dir = Path(path)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(checkpoint_dir)
        self.tokenizer.save_pretrained(checkpoint_dir)

    def _sample_prompt_batch(self, train_examples: list[dict]) -> list[dict]:
        if len(train_examples) <= self.config.prompt_batch_size:
            return train_examples
        indices = self._rng.sample(range(len(train_examples)), self.config.prompt_batch_size)
        return [train_examples[index] for index in indices]

    def _best_of_n(self, correctness: list[float], group_size: int) -> float:
        hits = 0.0
        num_groups = 0
        for group_start in range(0, len(correctness), group_size):
            group = correctness[group_start:group_start + group_size]
            hits += 1.0 if any(score > 0.0 for score in group) else 0.0
            num_groups += 1
        return hits / max(num_groups, 1)

    def _log_metrics(self, step: int, metrics: dict[str, float]) -> None:
        flat = " ".join(f"{key}={value:.4f}" for key, value in metrics.items() if key != "step")
        print(f"[train step {step}] {flat}")

    def _write_history(self, history: list[dict[str, float]], path: Path) -> None:
        path.write_text(json.dumps(history, indent=2))
