"""
actions.py

Define o espaço de ações do agente.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Action:
    id: int
    top_k: int
    use_reranker: bool


ACTIONS = [

    Action(0, 4, False),

    Action(1, 4, True),

    Action(2, 6, False),

    Action(3, 6, True),

    Action(4, 8, False),

    Action(5, 8, True),

]


def get_action(action_id: int) -> Action:
    return ACTIONS[action_id]


def num_actions() -> int:
    return len(ACTIONS)