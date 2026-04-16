"""
Evaluate a policy or adapter on GSM8K.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.data.gsm8k_dataset import GSM8KDataset
from src.evaluation.reasoning_evaluator import (
    evaluate_reasoning_policy,
    save_evaluation_summary,
)
from src.model.model_loader import load_model_and_tokenizer
from src.rewards.composite_reward import CompositeRewardFunction
from src.training.config import load_experiment_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/reasoning_grpo.yaml",
        help="Path to YAML experiment config.",
    )
    parser.add_argument(
        "--adapter-path",
        default=None,
        help="Optional LoRA adapter checkpoint to evaluate.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON path for evaluation output.",
    )
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    if args.adapter_path:
        config.model.adapter_path = args.adapter_path

    dataset = GSM8KDataset(
        split=config.trainer.eval_split,
        max_samples=config.trainer.max_eval_samples,
    ).as_list()
    model, tokenizer = load_model_and_tokenizer(config.model)
    reward_fn = CompositeRewardFunction(config.reward)

    summary = evaluate_reasoning_policy(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        reward_fn=reward_fn,
        config=config.evaluation,
    )

    output_path = args.output or str(Path(config.trainer.output_dir) / "eval_summary.json")
    save_evaluation_summary(summary, output_path)
    print(f"Saved evaluation summary to {output_path}")
    print(f"accuracy={summary.accuracy:.4f} avg_reward={summary.avg_total_reward:.4f}")


if __name__ == "__main__":
    main()
