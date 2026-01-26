from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import copy
import random
from typing import Deque, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from rll.cart_pole.agent import BaseAgent
from rll.cart_pole.model import LinearModel
from rll.cart_pole.utils import Hyperparameter


@dataclass
class DQNHyperparameters(Hyperparameter):
    """Configuration for a DQN agent.

    Attributes:
        gamma: Discount factor applied to future rewards.
        learning_rate: Optimizer learning rate for the Q-network.
        batch_size: Number of transitions sampled per gradient step.
        replay_capacity: Maximum number of transitions stored in replay.
        min_replay_size: Minimum transitions required before learning.
        epsilon_start: Initial exploration probability.
        epsilon_end: Final exploration probability after decay.
        epsilon_decay_steps: Number of steps over which epsilon decays linearly.
        target_update_interval: Steps between syncing target network weights.
        max_grad_norm: If set, clips gradients to this L2 norm.
    """

    gamma: float = 0.99
    learning_rate: float = 3e-4
    batch_size: int = 64
    replay_capacity: int = 50_000
    min_replay_size: int = 1_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 10_000
    target_update_interval: int = 1_000
    max_grad_norm: float | None = 10.0


Transition = Tuple[np.ndarray, int, float, np.ndarray, bool]


class DQNAgent(BaseAgent):
    """Deep Q-Network agent with replay buffer and target network.

    The agent interacts with an environment, stores transitions in replay,
    and performs Q-learning updates using a separate target network to
    stabilize training.
    """

    def __init__(self, env, hyperparameters: DQNHyperparameters):
        """Create a DQN agent for a Gymnasium-style environment.

        Args:
            env: Environment with discrete action space and vector observations.
            hyperparameters: DQNHyperparameters instance.
        """
        self.env = env
        self.hp = hyperparameters
        self.device = torch.device(
            "mps" if torch.backends.mps.is_available() else "cpu"
        )

        num_features = int(env.observation_space.shape[0])
        num_actions = int(env.action_space.n)

        self.model = LinearModel(
            num_of_features=num_features, num_of_outputs=num_actions
        )
        self.model.to(self.device)
        self.target_model = copy.deepcopy(self.model)
        self.target_model.to(self.device)
        self.target_model.eval()

        self.optimizer = optim.Adam(self.model.parameters(), lr=self.hp.learning_rate)
        self.replay: Deque[Transition] = deque(maxlen=self.hp.replay_capacity)
        self.total_steps = 0

    def epsilon(self) -> float:
        """Return the current epsilon for epsilon-greedy exploration."""
        if self.total_steps >= self.hp.epsilon_decay_steps:
            return self.hp.epsilon_end
        slope = (
            self.hp.epsilon_end - self.hp.epsilon_start
        ) / self.hp.epsilon_decay_steps
        return self.hp.epsilon_start + slope * self.total_steps

    def get_action(self, state: np.ndarray, explore: bool = True) -> int:
        """Select an action using epsilon-greedy policy.

        Args:
            state: Current observation.
            explore: If False, always pick greedy action.

        Returns:
            Action index.
        """
        if explore and random.random() < self.epsilon():
            return int(self.env.action_space.sample())
        state_t = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state_t)
        return int(torch.argmax(q_values, dim=1).item())

    def remember(self, transition: Transition) -> None:
        """Store a transition in the replay buffer."""
        self.replay.append(transition)

    def can_learn(self) -> bool:
        """Return True if replay has enough samples to start learning."""
        return len(self.replay) >= self.hp.min_replay_size

    def sample_batch(self) -> Transition:
        """Sample a minibatch uniformly from replay.

        Returns:
            Tuple of (states, actions, rewards, next_states, dones) arrays.
        """
        batch = random.sample(self.replay, self.hp.batch_size)
        states, actions, rewards, next_states, dones = map(np.array, zip(*batch))
        print(
            type(states), type(actions), type(rewards), type(next_states), type(dones)
        )
        return states, actions, rewards, next_states, dones

    def learn(self) -> float | None:
        """Perform one DQN update step.

        Returns:
            Loss value if an update was performed, otherwise None.
        """
        if not self.can_learn():
            return None

        states, actions, rewards, next_states, dones = self.sample_batch()
        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.int64, device=self.device)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states_t = torch.as_tensor(
            next_states, dtype=torch.float32, device=self.device
        )
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        q_values = self.model(states_t)
        q_action = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q = self.target_model(next_states_t).max(dim=1).values
            target = rewards_t + self.hp.gamma * (1 - dones_t) * next_q

        loss = F.smooth_l1_loss(q_action, target)

        self.optimizer.zero_grad()
        loss.backward()
        if self.hp.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.hp.max_grad_norm
            )
        self.optimizer.step()

        if self.total_steps % self.hp.target_update_interval == 0:
            self.target_model.load_state_dict(self.model.state_dict())

        return float(loss.item())

    def update(
        self,
        state: np.ndarray,
        action: int | np.intp,
        reward: float,
        next_state: np.ndarray,
        done: bool | None = None,
    ) -> float | None:
        """Record a transition and perform a learning step.

        Args:
            state: Current observation.
            action: Action taken.
            reward: Reward received.
            next_state: Next observation.
            done: Whether the episode terminated after this transition.

        Returns:
            Loss value if an update was performed, otherwise None.
        """
        transition = (state, int(action), float(reward), next_state, bool(done))
        self.remember(transition)
        self.total_steps += 1
        return self.learn()

    def save_checkpoint(self, path: str) -> None:
        """Save model, target model, optimizer, and step counter."""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "target_model_state_dict": self.target_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "total_steps": self.total_steps,
            "hyperparameters": self.hp,
        }
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str) -> None:
        """Load model, target model, optimizer, and step counter."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.target_model.load_state_dict(checkpoint["target_model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.total_steps = int(checkpoint.get("total_steps", 0))
        self.target_model.eval()

    def save(self, path: str) -> None:
        """Save a DQN checkpoint (wrapper for compatibility with BaseAgent)."""
        self.save_checkpoint(path)

    def load(self, path: str) -> None:
        """Load a DQN checkpoint (wrapper for compatibility with BaseAgent)."""
        self.load_checkpoint(path)
