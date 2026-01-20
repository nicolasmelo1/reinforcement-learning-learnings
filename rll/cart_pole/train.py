import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from rll.cart_pole.utils import Hyperparameters
from rll.cart_pole.agent import RandomAgent
from rll.cart_pole.loop import loop


def train():
    env = gym.make("CartPole-v1")
    hyperparameters = Hyperparameters()
    for hyperparameter in hyperparameters.get_hyperparameter():
        agent = RandomAgent(env, hyperparameter)
        reward_per_episode, _ = loop(agent, hyperparameter)
        reward_avg, reward_std = np.mean(reward_per_episode), np.std(reward_per_episode)
        print(f"Reward avg: {reward_avg}, std: {reward_std}")
        print(f"Hyperparameter: {hyperparameter.alpha}, {hyperparameter.gamma}")

        _, ax = plt.subplots(figsize=(10, 5))
        ax.set_title("Rewards")
        pd.Series(reward_per_episode).plot(kind="hist", bins=100)
        plt.show()
