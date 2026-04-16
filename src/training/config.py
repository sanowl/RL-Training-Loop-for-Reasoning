"""
Experiment configuration for multi-trajectory reasoning RL.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.model.model_loader import ModelConfig
from src.rewards.composite_reward import RewardConfig
from src.utils.config import dataclass_to_dict, load_yaml_into_dataclass


@dataclass
class GenerationConfig:
    max_new_tokens: int = 192
    temperature: float = 0.8
    top_p: float = 0.95
    do_sample: bool = True


@dataclass
class TrainerConfig:
    seed: int = 42
    train_split: str = "train"
    eval_split: str = "test"
    max_train_samples: int | None = 256
    max_eval_samples: int | None = 64
    prompt_batch_size: int = 2
    num_trajectories: int = 4
    total_updates: int = 100
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    grad_clip_norm: float = 1.0
    kl_beta: float = 0.02
    reward_epsilon: float = 1e-4
    max_prompt_length: int = 512
    log_every: int = 1
    save_every: int = 50
    output_dir: str = "outputs/reasoning_grpo"


@dataclass
class EvaluationConfig:
    batch_size: int = 4
    max_new_tokens: int = 192
    temperature: float = 0.0
    top_p: float = 1.0
    num_generations_per_prompt: int = 1
    save_predictions: bool = True


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def to_dict(self) -> dict:
        return dataclass_to_dict(self)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Loads an experiment YAML file into nested dataclasses."""
    return load_yaml_into_dataclass(path, ExperimentConfig())
