"""
trainer.py

Executa o treinamento do agente Q-Learning.
"""

import matplotlib.pyplot as plt

from rl.environment import RAGEnvironment
from rl.q_learning import QLearningAgent


class Trainer:

    def __init__(self, questions, model_name="openai"):

        self.questions = questions

        self.env = RAGEnvironment(model_name)

        self.agent = QLearningAgent()

        self.rewards = []

        self.epsilon_history = []

    # ----------------------------------------------------

    @staticmethod
    def moving_average(values, window=10):

        averages = []

        for i in range(len(values)):

            start = max(0, i - window + 1)

            averages.append(

                sum(values[start:i+1]) /

                len(values[start:i+1])

            )

        return averages

    # ----------------------------------------------------

    def train(self, episodes=200):

        print("\n")
        print("="*70)
        print("INICIANDO TREINAMENTO")
        print("="*70)

        print(f"Episódios           : {episodes}")
        print(f"Estados             : 3")
        print(f"Ações               : 6")
        print(f"Epsilon inicial     : {self.agent.epsilon:.2f}")

        print()

        print("="*70)
        print("Q-TABLE INICIAL")
        print("="*70)

        print(self.agent.q_table)

        print()

        estados = [

            "Pergunta Curta",

            "Pergunta Média",

            "Pergunta Longa"

        ]

        for episode in range(episodes):

            question = self.questions[
                episode % len(self.questions)
            ]

            state = self.env.reset(question)

            action = self.agent.choose_action(state)

            next_state, reward, done, info = self.env.step(action)

            old_q, new_q = self.agent.update(

                state,

                action,

                reward,

                next_state,

            )

            self.agent.decay_epsilon()

            self.rewards.append(reward)

            self.epsilon_history.append(
                self.agent.epsilon
            )

            print("="*70)

            print(f"EPISÓDIO {episode+1}")

            print("="*70)

            print(f"Estado             : {estados[state.question_length]}")

            print()

            print("AÇÃO")

            print(f"Top-K              : {info['action'].top_k}")

            print(f"Reranker           : {info['action'].use_reranker}")

            print()

            print("AMBIENTE")

            print(f"Tempo              : {info['metrics']['timings']['total']:.2f}s")

            print(f"Documentos         : {info['metrics']['retrieved_docs']}")

            print()

            print("REWARD")

            print(f"Reward             : {reward:.3f}")

            print()

            print("Q-LEARNING")

            print(f"Q Antigo           : {old_q:.3f}")

            print(f"Q Novo             : {new_q:.3f}")

            print()

            print(f"Epsilon            : {self.agent.epsilon:.3f}")

            print()

        print("="*70)
        print("TREINAMENTO FINALIZADO")
        print("="*70)

        print()

        print("="*70)
        print("Q-TABLE FINAL")
        print("="*70)

        print(self.agent.q_table)

        self.agent.learned_policy()

        print()

        print("="*70)
        print("RESUMO")
        print("="*70)

        print(f"Episódios          : {episodes}")

        print(f"Reward médio       : {sum(self.rewards)/len(self.rewards):.3f}")

        print(f"Epsilon final      : {self.agent.epsilon:.3f}")

    # ----------------------------------------------------

    def plot_rewards(self):

        plt.figure(figsize=(10,5))

        plt.plot(self.rewards)

        plt.title("Reward por Episódio")

        plt.xlabel("Episódio")

        plt.ylabel("Reward")

        plt.grid(True)

        plt.tight_layout()

        plt.show()

        # -------------------------

        avg = self.moving_average(self.rewards)

        plt.figure(figsize=(10,5))

        plt.plot(avg)

        plt.title("Média Móvel da Reward")

        plt.xlabel("Episódio")

        plt.ylabel("Reward")

        plt.grid(True)

        plt.tight_layout()

        plt.show()

    # ----------------------------------------------------

    def plot_epsilon(self):

        plt.figure(figsize=(10,5))

        plt.plot(self.epsilon_history)

        plt.title("Decaimento do Epsilon")

        plt.xlabel("Episódio")

        plt.ylabel("Epsilon")

        plt.grid(True)

        plt.tight_layout()

        plt.show()