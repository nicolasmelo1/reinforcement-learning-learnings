from typing import Optional, cast
from pathlib import Path
import os
import random as rd
import seaborn as sns
import multiprocessing as mp
import gymnasium as gym
import numpy as np
import pandas as pd
from rll.mountain_car_sarsa.agent import BaseAgent, SarsaAgent
from rll.mountain_car_sarsa.utils import Hyperparameter, Hyperparameters

import matplotlib as mpl

mpl.use("module://matplotlib-backend-kitty")

import matplotlib.pyplot as plt


MODEL_DIR = "rll/mountain_car_sarsa/model"


def _model_path(model: str) -> str:
    if os.path.isabs(model) or model.startswith(MODEL_DIR):
        return model
    return os.path.join(MODEL_DIR, model)


def _model_filename(idx: int, hyperparameter: Hyperparameter) -> str:
    alpha = str(hyperparameter.alpha).replace(".", "-")
    gamma = str(hyperparameter.gamma).replace(".", "-")
    return f"model_alpha_{alpha}_gamma_{gamma}_run_{idx}.pkl"


def run(
    model: Optional[str] = None,
    eval_episilon: float = 0.00,
    max_episodes: int = 100,
    max_steps: int = 1000,
    output_dir: str = "rll/mountain_car_sarsa/run_results",
):
    models_to_run = os.listdir(MODEL_DIR) if model is None else [model]
    os.makedirs(output_dir, exist_ok=True)

    for model in models_to_run:
        print(f"Running model: {model}")

        env = gym.make("MountainCar-v0", render_mode="human")
        # env.metadata["render_fps"] = 360
        agent = SarsaAgent.load(_model_path(model))
        agent.env = env

        rows = []
        for episode in range(max_episodes):
            state, _ = env.reset()
            done = False
            total_reward = 0.0
            max_position = -99.0
            steps = 0
            while not done:
                if rd.random() < eval_episilon:
                    action = env.action_space.sample()
                else:
                    action = agent.get_action(cast(np.ndarray, state))

                state, reward, done, _, _ = env.step(action)
                total_reward += float(reward)
                steps += 1
                if state[0] > max_position:
                    max_position = float(state[0])
                if steps >= max_steps:
                    break

            rows.append(
                {
                    "model": os.path.basename(_model_path(model)),
                    "episode": episode,
                    "reward": abs(total_reward),
                    "max_position": max_position,
                    "timesteps": steps,
                    "success": max_position > 0.5,
                    "truncated": steps >= max_steps and not done,
                }
            )

        output_csv = os.path.join(
            output_dir, f"{os.path.basename(_model_path(model))}.csv"
        )
        pd.DataFrame(rows).to_csv(output_csv, index=False)


def loop(agent: BaseAgent, hyperparameter: Hyperparameter):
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


def train_with_hyperparameter(idx: int, hyperparameter: Hyperparameter):
    print(
        f"Training with alpha: {hyperparameter.alpha} and gamma: {hyperparameter.gamma}"
    )
    env = gym.make("MountainCar-v0", render_mode="human")
    env.metadata["render_fps"] = 360
    agent = SarsaAgent(env, hyperparameter)
    rewards, max_positions = loop(agent, hyperparameter)
    os.makedirs(MODEL_DIR, exist_ok=True)
    agent.save(os.path.join(MODEL_DIR, _model_filename(idx, hyperparameter)))

    return pd.DataFrame(
        {
            "run_number": idx,
            "hyperparameters": f"alpha={hyperparameter.alpha}, gamma={hyperparameter.gamma}",
            "model": _model_filename(idx, hyperparameter),
            "episode": np.arange(hyperparameter.num_of_episodes),
            "reward": [abs(r) for r in rewards],
            "max_position": max_positions,
        }
    )


def evaluate_model(
    model: str, episodes: int = 100, eval_episilon: float = 0.0
) -> pd.DataFrame:
    env = gym.make("MountainCar-v0")
    agent = SarsaAgent.load(_model_path(model))
    agent.env = env

    rows = []
    for episode in range(episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0.0
        max_position = -99.0
        steps = 0

        while not done:
            if rd.random() < eval_episilon:
                action = env.action_space.sample()
            else:
                action = agent.get_action(cast(np.ndarray, state))

            state, reward, done, _, _ = env.step(action)
            total_reward += float(reward)
            steps += 1
            if state[0] > max_position:
                max_position = float(state[0])

        rows.append(
            {
                "model": os.path.basename(_model_path(model)),
                "episode": episode,
                "reward": abs(total_reward),
                "max_position": max_position,
                "timesteps": steps,
                "success": max_position > 0.5,
            }
        )

    return pd.DataFrame(rows)


def train_with_hyperparameters():
    hyperparamenters = Hyperparameters(
        [
            Hyperparameter(0.8, 0.6, num_of_episodes=100),
            # Hyperparameter(0.9, 0.6, num_of_episodes=100),
            # Hyperparameter(0.95, 0.6, num_of_episodes=100),
            # Hyperparameter(0.8, 0.7, num_of_episodes=100),
            # Hyperparameter(0.9, 0.7, num_of_episodes=50wp00),
            # Hyperparameter(0.95, 0.7, num_of_episodes=5000),
            # Hyperparameter(0.8, 0.8, num_of_episodes=5000),
            # Hyperparameter(0.9, 0.8, num_of_episodes=5000),
            # Hyperparameter(0.95, 0.8, num_of_episodes=5000),
        ]
    )

    with mp.Pool(len(hyperparamenters.agent_hyperparameter)) as pool:
        results = pd.concat(
            pool.starmap(
                train_with_hyperparameter,
                [
                    (i, hyperparameter)
                    for i, hyperparameter in enumerate(
                        hyperparamenters.agent_hyperparameter
                    )
                ],
            ),
            ignore_index=True,
        )

    results.to_csv("rll/mountain_car_sarsa/results.csv")
    print(results)

    fig, ax = plt.subplots()
    sns.lineplot(
        data=results,
        x="episode",
        y="reward",  # or "max_position"
        units="run_number",
        estimator=None,
        hue="hyperparameters",
        ax=ax,
        dashes=True,
        errorbar=None,
    )
    ax.grid(False)
    fig.tight_layout()
    fig.show()


def check_success_rate():
    dir_path = Path("rll/mountain_car_sarsa/run_results")
    csvs = sorted(p for p in dir_path.iterdir() if p.suffix == ".csv")

    rows = []
    for csv in csvs:
        df = pd.read_csv(csv)
        success_rate = df["success"].mean()
        rows.append(
            {"model": csv.name, "success_rate": success_rate, "episodes": len(df)}
        )

    summary = pd.DataFrame(rows).sort_values("success_rate", ascending=False)
    print(summary.to_string(index=False))
