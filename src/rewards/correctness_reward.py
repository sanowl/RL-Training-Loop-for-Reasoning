"""
Final-answer correctness reward for GSM8K.
Extracts the numeric answer from model output and compares to ground truth.
"""
import re
from typing import Optional


class CorrectnessReward:
    """
    Binary correctness reward for the final answer on GSM8K.
    Handles multiple answer formats in model outputs.
    """

    def __init__(
        self,
        reward_correct: float = 1.0,
        reward_wrong: float = 0.0,
    ):
        self.reward_correct = reward_correct
        self.reward_wrong = reward_wrong

    def extract_answer(self, text: str) -> Optional[float]:
        """
        Extracts numeric final answer from model output.

        Handles:
          - '#### 42'
          - 'The answer is 42'
          - 'Answer: 42'
          - '= 42' at end of a line

        Returns float or None.
        """
        # Primary: GSM8K-style #### delimiter
        m = re.search(r"####\s*([\d,\.]+)", text)
        if m:
            return _to_float(m.group(1))

        patterns = [
            r"[Tt]he\s+(?:final\s+)?answer\s+is\s*([\d,\.]+)",
            r"[Aa]nswer:\s*([\d,\.]+)",
            r"[Tt]herefore[,\s]+.*?([\d,\.]+)\s*$",
            r"=\s*([\d,\.]+)\s*$",
        ]
        for pat in patterns:
            m = re.search(pat, text, re.MULTILINE)
            if m:
                return _to_float(m.group(1))

        # Last resort: last number in the text
        numbers = re.findall(r"[\d,\.]+", text)
        if numbers:
            return _to_float(numbers[-1])

        return None

    def score(self, prediction: str, ground_truth: str) -> float:
        """
        Compares predicted and ground truth answers.

        Args:
            prediction: Model output string.
            ground_truth: Reference solution string (or just the number).
        Returns:
            reward_correct or reward_wrong.
        """
        pred_val = self.extract_answer(prediction)
        true_val = self.extract_answer(ground_truth)

        if pred_val is None or true_val is None:
            return self.reward_wrong

        # Allow tiny floating-point tolerance
        if abs(pred_val - true_val) < 1e-3 * max(1.0, abs(true_val)):
            return self.reward_correct

        return self.reward_wrong


def _to_float(s: str) -> Optional[float]:
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None
