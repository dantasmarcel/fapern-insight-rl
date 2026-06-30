"""
states.py

Representação dos estados do ambiente.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class State:

    question_length: int


def classify_question_length(question: str) -> int:

    words = len(question.split())

    if words <= 8:
        return 0

    elif words <= 20:
        return 1

    return 2