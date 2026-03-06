from rll.cart_pole.utils import Hyperparameter
from rll.cart_pole.agent import BaseAgent
import random as rd
from typing import cast
import numpy as np


def loop(
    agent: BaseAgent, hyperparameter: Hyperparameter
) -> tuple[list[float], list[float]]:
    episilon_decay = hyperparameter.episilon_decay_builder(
        decay_end=hyperparameter.num_of_episodes
    )
    reward_per_episode: list[float] = []
    max_position_per_episode: list[float] = []

    for episode in range(hyperparameter.num_of_episodes):
        rewards = 0
        max_position = -99

        (state, _) = agent.env.reset()

        done = False
        while not done:
            epsilon = episilon_decay(episode)
            if rd.random() < epsilon:
                action = agent.env.action_space.sample()
            else:
                action = agent.get_action(cast(np.ndarray, state))

            next_state, reward, done, _, _ = agent.env.step(action)

            agent.update(
                cast(np.ndarray, state),
                action,
                cast(float, reward),
                cast(np.ndarray, next_state),
            )

            rewards += cast(float, reward)
            if next_state[0] > max_position:
                max_position = next_state[0]

            state = next_state

        reward_per_episode.append(rewards)
        max_position_per_episode.append(max_position)

    return reward_per_episode, max_position_per_episode
