from rl.actions import get_action
from rl.reward import calculate_reward
from rl.states import (
    classify_question_length,
    classify_similarity,
    State,
)


def main():

    print("=" * 50)
    print("ACTIONS")
    print("=" * 50)

    for i in range(6):
        print(get_action(i))

    print()

    print("=" * 50)
    print("STATE")
    print("=" * 50)

    question = "Quais documentos são obrigatórios para prestação de contas?"

    q_size = classify_question_length(question)

    similarity = classify_similarity(0.81)

    state = State(q_size, similarity)

    print(state)

    print()

    print("=" * 50)
    print("REWARD")
    print("=" * 50)

    reward = calculate_reward(
        similarity=0.81,
        execution_time=0.40,
        use_reranker=True,
    )

    print(reward)


if __name__ == "__main__":
    main()