"""
GSM8K dataset loading, prompt formatting, and step parsing.
"""
import re
from typing import Optional
from datasets import load_dataset, Dataset


PROMPT_TEMPLATE = """\
Solve the following math problem step by step. Show your work clearly.
At the end, write your final answer as: #### <number>

Problem: {question}

Solution:"""


class GSM8KDataset:
    """Wraps HuggingFace GSM8K, adds prompt formatting and step parsing."""

    def __init__(self, split: str = "train", max_samples: Optional[int] = None):
        self.split = split
        self.max_samples = max_samples
        self._dataset: Optional[Dataset] = None

    def load(self) -> Dataset:
        """Loads gsm8k 'main' config, applies formatting, returns Dataset."""
        raw = load_dataset("gsm8k", "main", split=self.split)
        if self.max_samples is not None:
            raw = raw.select(range(min(self.max_samples, len(raw))))
        self._dataset = raw
        return self._dataset

    @property
    def dataset(self) -> Dataset:
        if self._dataset is None:
            self.load()
        return self._dataset

    def format_prompt(self, question: str) -> str:
        """
        Formats a GSM8K question into an instruction-following prompt.
        Forces chain-of-thought with step markers.
        """
        return PROMPT_TEMPLATE.format(question=question.strip())

    def parse_reference_steps(self, solution: str) -> list[str]:
        """
        Parses a GSM8K reference solution into reasoning steps.

        GSM8K uses:
          - '<<expr=result>>' for arithmetic annotations (inline)
          - '####' as the final answer delimiter

        Returns list of step strings; last element is the '#### N' line.
        """
        lines = [l.strip() for l in solution.strip().split("\n") if l.strip()]
        steps = []
        for line in lines:
            # Normalise arithmetic annotations but keep the line
            clean = line.strip()
            if clean:
                steps.append(clean)
        return steps

    def extract_final_answer(self, text: str) -> Optional[str]:
        """
        Extracts the numeric answer from model output or reference solution.

        Handles:
          - '#### 42'
          - 'The answer is 42'
          - 'Answer: 42'
          - '= 42' at end of line
        Returns the numeric string (e.g. '42') or None.
        """
        # Primary: GSM8K-style #### delimiter
        m = re.search(r"####\s*([\d,\.]+)", text)
        if m:
            return _clean_number(m.group(1))

        # Secondary: natural language patterns
        patterns = [
            r"[Tt]he answer is\s*([\d,\.]+)",
            r"[Aa]nswer:\s*([\d,\.]+)",
            r"=\s*([\d,\.]+)\s*$",
        ]
        for pat in patterns:
            m = re.search(pat, text, re.MULTILINE)
            if m:
                return _clean_number(m.group(1))

        # Fallback: last number in text
        numbers = re.findall(r"[\d,\.]+", text)
        if numbers:
            return _clean_number(numbers[-1])

        return None

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict:
        item = self.dataset[idx]
        return {
            "question": item["question"],
            "answer": item["answer"],
            "prompt": self.format_prompt(item["question"]),
            "reference_steps": self.parse_reference_steps(item["answer"]),
            "ground_truth": self.extract_final_answer(item["answer"]),
        }

    def as_list(self) -> list[dict]:
        return [self[i] for i in range(len(self))]


def _clean_number(s: str) -> str:
    """Strip commas and trailing dots from a number string."""
    return s.replace(",", "").rstrip(".")
