__all__ = [
    "EvaluationConfig",
    "ExperimentConfig",
    "GenerationConfig",
    "GRPOTrainer",
    "TrainerConfig",
    "load_experiment_config",
]


def __getattr__(name: str):
    if name in {
        "EvaluationConfig",
        "ExperimentConfig",
        "GenerationConfig",
        "TrainerConfig",
        "load_experiment_config",
    }:
        from src.training.config import (
            EvaluationConfig,
            ExperimentConfig,
            GenerationConfig,
            TrainerConfig,
            load_experiment_config,
        )

        exports = {
            "EvaluationConfig": EvaluationConfig,
            "ExperimentConfig": ExperimentConfig,
            "GenerationConfig": GenerationConfig,
            "TrainerConfig": TrainerConfig,
            "load_experiment_config": load_experiment_config,
        }
        return exports[name]

    if name == "GRPOTrainer":
        from src.training.grpo_trainer import GRPOTrainer

        return GRPOTrainer

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
