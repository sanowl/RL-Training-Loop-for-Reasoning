"""
Composite reward function:

    R = correctness_weight * C
      + step_weight * S
      - lambda_efficiency * (tokens_used / max_tokens)

Anti-reward-hacking guard:
    If tokens_used < min_length_threshold, R = -1.0 unconditionally.
"""
from dataclasses import dataclass, field
from typing import Optional

from src.rewards.step_reward import StepRewardModel, StepRewardConfig
from src.rewards.correctness_reward import CorrectnessReward
from src.data.gsm8k_dataset import GSM8KDataset


@dataclass
class RewardConfig:
    lambda_efficiency: float = 0.1       # penalty weight for token use
    max_tokens: int = 512                 # normalization denominator
    step_weight: float = 0.3             # weight of step reward
    correctness_weight: float = 1.0      # weight of final answer reward
    min_length_threshold: int = 20       # anti-hacking: penalize < N tokens
    step_aggregation: str = "mean"       # how to aggregate per-step rewards


@dataclass
class RewardOutput:
    total_reward: float
    correctness_reward: float
    step_reward: float
    efficiency_penalty: float
    tokens_used: int
    step_rewards: list[float] = field(default_factory=list)


class CompositeRewardFunction:
    """
    Combines correctness, step-level, and efficiency rewards.

    Anti-reward-hacking:
      - Responses shorter than min_length_threshold tokens → R = -1.0
      - Efficiency penalty is normalized to [0,1], so correctness always
        dominates even at λ=0.5 (max penalty = 0.5, correct answer = 1.0)
      - Step reward ceiling via StepRewardConfig.max_steps
    """

    def __init__(
        self,
        config: RewardConfig = RewardConfig(),
        step_model: Optional[StepRewardModel] = None,
        correctness_model: Optional[CorrectnessReward] = None,
    ):
        self.config = config
        self.step_model = step_model or StepRewardModel(StepRewardConfig())
        self.correctness_model = correctness_model or CorrectnessReward()
        self._dataset_helper = GSM8KDataset.__new__(GSM8KDataset)

    def compute(
        self,
        prediction: str,
        ground_truth: str,
        tokens_used: int,
        parsed_steps: Optional[list[str]] = None,
        reference_steps: Optional[list[str]] = None,
    ) -> RewardOutput:
        """
        Full reward computation for a single (prediction, ground_truth) pair.

        Args:
            prediction: Model-generated response.
            ground_truth: Reference solution from GSM8K.
            tokens_used: Token count of the response portion only.
            parsed_steps: Pre-parsed steps (optional; parsed here if None).
            reference_steps: Pre-parsed reference steps (optional).
        Returns:
            RewardOutput dataclass with all reward components.
        """
        # Anti-hacking hard floor
        if tokens_used < self.config.min_length_threshold:
            return RewardOutput(
                total_reward=-1.0,
                correctness_reward=0.0,
                step_reward=0.0,
                efficiency_penalty=0.0,
                tokens_used=tokens_used,
                step_rewards=[],
            )

        # Correctness
        C = self.correctness_model.score(prediction, ground_truth)

        # Step-level reward
        if parsed_steps is None:
            parsed_steps = _parse_steps_from_text(prediction)
        step_rewards = self.step_model.score_steps(parsed_steps, reference_steps)
        S = self.step_model.aggregate_step_rewards(
            step_rewards, aggregation=self.config.step_aggregation
        )

        # Efficiency penalty (normalised to [0, 1])
        E = min(tokens_used / self.config.max_tokens, 1.0)

        total = (
            self.config.correctness_weight * C
            + self.config.step_weight * S
            - self.config.lambda_efficiency * E
        )

        return RewardOutput(
            total_reward=total,
            correctness_reward=C,
            step_reward=S,
            efficiency_penalty=self.config.lambda_efficiency * E,
            tokens_used=tokens_used,
            step_rewards=step_rewards,
        )

    def batch_compute(
        self,
        predictions: list[str],
        ground_truths: list[str],
        tokens_used: list[int],
        parsed_steps_list: Optional[list[Optional[list[str]]]] = None,
        reference_steps_list: Optional[list[Optional[list[str]]]] = None,
    ) -> list[RewardOutput]:
        """Vectorized reward computation for a full GRPO batch."""
        if parsed_steps_list is None:
            parsed_steps_list = [None] * len(predictions)
        if reference_steps_list is None:
            reference_steps_list = [None] * len(predictions)

        return [
            self.compute(pred, gt, tok, ps, rs)
            for pred, gt, tok, ps, rs in zip(
                predictions, ground_truths, tokens_used,
                parsed_steps_list, reference_steps_list,
            )
        ]


def _parse_steps_from_text(text: str) -> list[str]:
    """
    Simple step parser for model-generated text.
    Splits on newlines, handles 'Step N:' prefixes.
    """
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    steps = []
    for line in lines:
        # Strip 'Step N:' prefix if present
        clean = line
        if clean:
            steps.append(clean)
    return steps
