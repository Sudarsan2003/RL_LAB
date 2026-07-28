import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

print("Gymnasium Version:", gym.__version__)

env = gym.make("CartPole-v1")
observation, info = env.reset()

print("\nInitial Observation:")
print(observation)

print("\nEnvironment Information:")
print(info)

print("\nObservation Space:")
print(env.observation_space)

print("\nAction Space:")
print(env.action_space)

print("\nObservation Space Type:")
print(type(env.observation_space))

print("\nNumber of Possible Actions:")
print(env.action_space.n)

done = False
step = 0
cumulative_reward = 0

while not done:
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    step += 1
    cumulative_reward += reward
    print(f"Step Number: {step}")
    print(f"Selected Action: {action}")
    print(f"Observation: {observation}")
    print(f"Reward: {reward}")
    print(f"Episode Status: {'Finished' if done else 'Running'}")
    print("-" * 50)

print("Total Number of Steps:", step)
print("Cumulative Reward:", cumulative_reward)

env.close()