"""
q_learning.py

Implementação do algoritmo Q-Learning.
"""

import random
import numpy as np

from rl.actions import get_action, num_actions


class QLearningAgent:

    def __init__(
        self,
        alpha=0.10,
        gamma=0.90,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.05,
    ):

        self.alpha = alpha
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        # 3 estados (curta, média, longa)
        # 6 ações

        self.q_table = np.zeros((3, num_actions()))

    # ----------------------------------

    def state_index(self, state):

        return state.question_length

    # ----------------------------------

    def choose_action(self, state):

        state_idx = self.state_index(state)

        # Exploração

        if random.random() < self.epsilon:

            return random.randint(
                0,
                num_actions() - 1
            )

        # Exploração da melhor ação

        return int(
            np.argmax(
                self.q_table[state_idx]
            )
        )

    # ----------------------------------

    def update(

        self,

        state,

        action,

        reward,

        next_state,

    ):

        s = self.state_index(state)

        ns = self.state_index(next_state)

        old_q = self.q_table[s][action]

        best_next_q = np.max(
            self.q_table[ns]
        )

        new_q = old_q + self.alpha * (

            reward

            + self.gamma * best_next_q

            - old_q

        )

        self.q_table[s][action] = new_q

        return old_q, new_q

    # ----------------------------------

    def decay_epsilon(self):

        self.epsilon = max(

            self.epsilon_min,

            self.epsilon * self.epsilon_decay,

        )

    # ----------------------------------

    def print_qtable(self):

        print()

        print("=" * 60)

        print("Q-TABLE")

        print("=" * 60)

        print(self.q_table)

        print()

    # ----------------------------------

    def learned_policy(self):

        print()

        print("=" * 60)

        print("POLÍTICA APRENDIDA")

        print("=" * 60)

        estados = [

            "Pergunta Curta",

            "Pergunta Média",

            "Pergunta Longa",

        ]

        for state in range(3):

            action_id = int(

                np.argmax(

                    self.q_table[state]

                )

            )

            action = get_action(action_id)

            print()

            print(estados[state])

            print(f"Melhor ação : {action_id}")

            print(f"Top-K       : {action.top_k}")

            print(f"Reranker    : {action.use_reranker}")

            print(

                f"Q-Value     : "

                f"{self.q_table[state][action_id]:.3f}"

            )