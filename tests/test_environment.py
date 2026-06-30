from rl.environment import RAGEnvironment

env = RAGEnvironment()

state = env.reset(
    "Quem pode participar do edital?"
)

print(state)

next_state, reward, done, info = env.step(2)

print()

print("Reward:", reward)

print()

print(info["action"])

print()

print(info["metrics"])