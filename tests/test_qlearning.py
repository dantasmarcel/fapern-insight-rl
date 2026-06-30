from rl.q_learning import QLearningAgent
from rl.states import State


agent = QLearningAgent()

state = State(
    question_length=0,
    similarity_level=0,
)

action = agent.choose_action(state)

print()

print("Action:", action)

print()

agent.print_qtable()