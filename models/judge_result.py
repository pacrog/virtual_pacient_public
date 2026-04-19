from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class BlockAResult:
    """Block A — medical correctness [0/1/2]."""
    score: int
    drug_correct: bool
    contraindications_checked: bool
    dosage_correct: bool
    error_types: List[str] = field(default_factory=list)


@dataclass
class BlockBResult:
    """Block B — commercial effectiveness [0/1]."""
    score: int
    alternative_offered: bool
    accompanying_need_identified: bool


def _grade(total: float) -> str:
    if total >= 85:
        return "отлично"
    if total >= 70:
        return "хорошо"
    if total >= 50:
        return "удовлетворительно"
    return "требует улучшения"


@dataclass
class JudgeResult:
    """
    Result of LLM-based scenario evaluation.

    total_score = block_a.score/2 * 70 + block_b.score * 30
    """
    block_a: BlockAResult
    block_b: BlockBResult
    feedback_text: str
    recommendations: List[str] = field(default_factory=list)

    @property
    def total_score(self) -> float:
        return round(self.block_a.score / 2 * 70 + self.block_b.score * 30, 1)

    @property
    def grade(self) -> str:
        return _grade(self.total_score)
