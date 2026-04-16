r"""
Per-step heuristic reward model for GSM8K reasoning chains.

Heuristics (in priority order):
  1. Arithmetic verification via <<expr=result>> annotations  (+0.5 / -0.3)
  2. Quantity propagation — step references a number from prior steps  (+0.3)
  3. Non-trivial length (>= min_step_length chars)                    (+0.1)
  4. Final answer format  (#### \d+)                                  (+0.2)

Anti-gaming guards:
  - Hard cap at max_steps rewarded steps
  - Repetition check: >80% overlap with any prior step → reward = 0
"""
import re
import operator
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class StepRewardConfig:
    correct_arithmetic_reward: float = 0.5
    wrong_arithmetic_penalty: float = -0.3
    quantity_propagation_reward: float = 0.3
    nontrivial_length_reward: float = 0.1
    final_answer_format_reward: float = 0.2
    min_step_length: int = 5          # chars; prevents trivially short steps
    max_steps: int = 20               # reward cap — ignore steps beyond this
    repetition_threshold: float = 0.8  # Jaccard similarity threshold


_OPS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "x": operator.mul,  # common OCR artefact
}

# Matches <<3+4=7>> style annotations
_ANNOTATION_RE = re.compile(r"<<\s*([\d\.,]+)\s*([+\-*/x])\s*([\d\.,]+)\s*=\s*([\d\.,]+)\s*>>")
_NUMBER_RE = re.compile(r"[\d]+(?:[.,]\d+)*")


class StepRewardModel:
    """Assigns per-step scalar rewards by heuristic analysis of GSM8K steps."""

    def __init__(self, config: StepRewardConfig = StepRewardConfig()):
        self.config = config

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score_steps(
        self,
        steps: list[str],
        reference_steps: Optional[list[str]] = None,
    ) -> list[float]:
        """
        Assigns a scalar reward to each reasoning step.

        Args:
            steps: Parsed step strings from model output.
            reference_steps: Optional reference solution steps (unused for now;
                             reserved for future alignment bonus).
        Returns:
            List of per-step rewards, same length as steps.
        """
        rewards = []
        seen_steps: list[str] = []

        for i, step in enumerate(steps[: self.config.max_steps]):
            r = self._score_single_step(step, seen_steps)
            rewards.append(r)
            seen_steps.append(step)

        # Steps beyond max_steps get zero reward
        rewards.extend([0.0] * max(0, len(steps) - self.config.max_steps))
        return rewards

    def aggregate_step_rewards(
        self,
        step_rewards: list[float],
        aggregation: str = "mean",
    ) -> float:
        """
        Reduces per-step rewards to a single scalar.

        Args:
            step_rewards: Per-step reward list.
            aggregation: 'mean', 'sum', 'last', or 'discounted' (γ=0.9).
        Returns:
            Scalar aggregate step reward.
        """
        if not step_rewards:
            return 0.0

        if aggregation == "mean":
            return sum(step_rewards) / len(step_rewards)
        elif aggregation == "sum":
            return sum(step_rewards)
        elif aggregation == "last":
            return step_rewards[-1]
        elif aggregation == "discounted":
            gamma = 0.9
            total = 0.0
            for i, r in enumerate(step_rewards):
                total += (gamma ** i) * r
            return total
        else:
            raise ValueError(f"Unknown aggregation: {aggregation!r}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _score_single_step(self, step: str, prior_steps: list[str]) -> float:
        """Score a single step given the prior context."""
        # Repetition guard
        if self._is_repetitive(step, prior_steps):
            return 0.0

        reward = 0.0

        # Heuristic 4: final answer format (check first — strongest signal)
        if re.match(r"####\s*[\d,\.]+", step.strip()):
            reward += self.config.final_answer_format_reward
            return reward  # no other heuristics needed for final answer

        # Heuristic 1: arithmetic annotation verification
        arith_result = self.verify_arithmetic_annotation(step)
        if arith_result is True:
            reward += self.config.correct_arithmetic_reward
        elif arith_result is False:
            reward += self.config.wrong_arithmetic_penalty

        # Heuristic 2: quantity propagation
        if self.check_step_references_prior(step, prior_steps):
            reward += self.config.quantity_propagation_reward

        # Heuristic 3: non-trivial length
        if len(step.strip()) >= self.config.min_step_length:
            reward += self.config.nontrivial_length_reward

        return reward

    def verify_arithmetic_annotation(self, step: str) -> Optional[bool]:
        """
        Parses <<a op b = c>> annotations and verifies correctness.

        Returns True if annotation correct, False if wrong, None if absent.
        """
        matches = _ANNOTATION_RE.findall(step)
        if not matches:
            return None

        all_correct = True
        for a_str, op_str, b_str, result_str in matches:
            try:
                a = float(a_str.replace(",", ""))
                b = float(b_str.replace(",", ""))
                expected = float(result_str.replace(",", ""))
                fn = _OPS.get(op_str)
                if fn is None:
                    continue
                if op_str in ("/", ) and b == 0:
                    continue
                computed = fn(a, b)
                # Allow small floating-point tolerance
                if abs(computed - expected) > 1e-3 * max(1, abs(expected)):
                    all_correct = False
            except (ValueError, ZeroDivisionError):
                all_correct = False

        return all_correct

    def check_step_references_prior(
        self,
        step: str,
        prior_steps: list[str],
    ) -> bool:
        """
        Heuristic: does this step reference a numeric quantity from prior steps?
        Uses number overlap between the current step and all prior steps.
        """
        if not prior_steps:
            return False
        step_numbers = set(_NUMBER_RE.findall(step))
        if not step_numbers:
            return False
        prior_text = " ".join(prior_steps)
        prior_numbers = set(_NUMBER_RE.findall(prior_text))
        # At least one number from this step appeared in prior steps
        return bool(step_numbers & prior_numbers)

    def _is_repetitive(self, step: str, prior_steps: list[str]) -> bool:
        """True if Jaccard similarity with any prior step exceeds threshold."""
        tokens_new = set(step.lower().split())
        if not tokens_new:
            return False
        for prior in prior_steps:
            tokens_prior = set(prior.lower().split())
            if not tokens_prior:
                continue
            intersection = tokens_new & tokens_prior
            union = tokens_new | tokens_prior
            if len(union) > 0 and len(intersection) / len(union) >= self.config.repetition_threshold:
                return True
        return False
