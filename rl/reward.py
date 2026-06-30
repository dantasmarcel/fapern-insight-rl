"""
reward.py

Função de recompensa do agente de RL.
A recompensa considera:

- tempo de execução;
- quantidade de documentos recuperados;
- custo do reranker.
"""


def calculate_reward(
    execution_time: float,
    retrieved_docs: int,
    use_reranker: bool,
):

    reward = 0.0

    # -------------------------------
    # Quanto menor o tempo, maior a recompensa
    # -------------------------------

    reward += max(
        0.0,
        1 - execution_time / 30
    )

    # -------------------------------
    # Quanto mais documentos encontrados,
    # melhor (limitado a +0.5)
    # -------------------------------

    reward += min(
        retrieved_docs / 10,
        0.5
    )

    # -------------------------------
    # Penalidade pelo custo do reranker
    # -------------------------------

    if use_reranker:

        reward -= 0.10

    return reward