import abc
import pickle
from typing import cast
from gymnasium import Env
from gymnasium.envs.classic_control.mountain_car import MountainCarEnv
from gymnasium.vector import VectorEnv
import numpy as np
from gymnasium import spaces
from rll.mountain_car_sarsa.utils import Hyperparameter


class BaseAgent(abc.ABC):
    env: Env | VectorEnv

    @abc.abstractmethod
    def get_action(self, state: np.ndarray) -> int | np.intp:
        pass

    @abc.abstractmethod
    def update(
        self,
        state: np.ndarray,
        action: int | np.intp,
        reward: float,
        next_state: np.ndarray,
    ):
        pass

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f, pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str):
        with open(path, "rb") as f:
            self = pickle.load(f)
        return self


class RandomAgent(BaseAgent):
    def __init__(self, env: Env | VectorEnv, hyperparameter: Hyperparameter):
        self.env = env
        self.hyperparameter = hyperparameter

    def get_action(self, state: np.ndarray) -> int:
        return self.env.action_space.sample()

    def update(
        self,
        state: np.ndarray,
        action: int | np.intp,
        reward: float,
        next_state: np.ndarray,
    ):
        pass


class SarsaAgent(BaseAgent):
    def __init__(self, env: Env | VectorEnv, hyperparameter: Hyperparameter):
        self.env = env
        self.hyperparameter = hyperparameter
        observation_space = env.observation_space
        action_space = env.action_space
        assert isinstance(observation_space, spaces.Box)
        assert isinstance(action_space, spaces.Discrete)
        high_vs_low_difference = observation_space.high - observation_space.low
        n_states = high_vs_low_difference * np.array([100, 1000])
        n_states = np.round(n_states, 0).astype(int) + 1
        n_actions = action_space.n

        self.q_table = np.zeros([n_states[0], n_states[1], n_actions])

    def __discretize_state(self, state: np.ndarray) -> np.ndarray:
        observation_space = self.env.observation_space
        assert isinstance(observation_space, spaces.Box)
        min_states = observation_space.low
        state_discretized = np.round(
            (state - min_states) * np.array([100, 1000]), 0
        ).astype(int)
        return state_discretized

    def get_action(self, state: np.ndarray) -> np.intp:
        state_discretized = self.__discretize_state(state)
        action = np.argmax(self.q_table[state_discretized[0], state_discretized[1]])
        return action

    def update(
        self,
        state: np.ndarray,
        action: int | np.intp,
        reward: float,
        next_state: np.ndarray,
    ):
        state_discretized = self.__discretize_state(state)
        next_state_discretized = self.__discretize_state(next_state)
        next_action = self.get_action(next_state)
        self.q_table[state_discretized[0], state_discretized[1], action] += (
            self.hyperparameter.alpha
            * (
                reward
                + self.hyperparameter.gamma
                * self.q_table[
                    next_state_discretized[0], next_state_discretized[1], next_action
                ]
                - self.q_table[state_discretized[0], state_discretized[1], action]
            )
        )
