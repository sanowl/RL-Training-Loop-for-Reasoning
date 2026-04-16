"""
Train a reasoning policy with multi-trajectory RL on GSM8K.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.gsm8k_dataset import GSM8KDataset
from src.evaluation.reasoning_evaluator import (
    evaluate_reasoning_policy,
    save_evaluation_summary,
)
from src.model.model_loader import load_model_and_tokenizer, load_reference_model
from src.rewards.composite_reward import CompositeRewardFunction
from src.training.config import load_experiment_config
from src.training.grpo_trainer import GRPOTrainer
from src.utils.seeding import set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/reasoning_grpo.yaml",
        help="Path to YAML experiment config.",
    )
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    set_global_seed(config.trainer.seed)

    output_dir = Path(config.trainer.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(config.to_dict(), indent=2))

    train_examples = GSM8KDataset(
        split=config.trainer.train_split,
        max_samples=config.trainer.max_train_samples,
    ).as_list()
    eval_examples = GSM8KDataset(
        split=config.trainer.eval_split,
        max_samples=config.trainer.max_eval_samples,
    ).as_list()

    model, tokenizer = load_model_and_tokenizer(config.model)
    reference_model = load_reference_model(config.model)
    reward_fn = CompositeRewardFunction(config.reward)

    trainer = GRPOTrainer(
        model=model,
        reference_model=reference_model,
        tokenizer=tokenizer,
        reward_fn=reward_fn,
        trainer_config=config.trainer,
        generation_config=config.generation,
    )

    history = trainer.train(train_examples)
    trainer.save_checkpoint(output_dir / "final_adapter")

    evaluation = evaluate_reasoning_policy(
        model=model,
        tokenizer=tokenizer,
        dataset=eval_examples,
        reward_fn=reward_fn,
        config=config.evaluation,
    )
    save_evaluation_summary(evaluation, output_dir / "eval_summary.json")

    print(f"Saved training history to {output_dir / 'train_history.json'}")
    print(f"Saved adapter to {output_dir / 'final_adapter'}")
    print(f"Eval accuracy={evaluation.accuracy:.4f} avg_reward={evaluation.avg_total_reward:.4f}")


if __name__ == "__main__":
    main()
