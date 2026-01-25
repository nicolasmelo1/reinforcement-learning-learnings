import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

from rll.cart_pole.dqn_agent import DQNAgent, DQNHyperparameters


def train():
    env = gym.make("CartPole-v1")
    hyperparameters = DQNHyperparameters()
    agent = DQNAgent(env, hyperparameters)

    num_episodes = 500
    log_every = 10
    rewards: list[float] = []
    losses: list[float] = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        done = False
        episode_reward = 0.0

        while not done:
            action = agent.get_action(state, explore=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            loss = agent.update(state, action, reward, next_state, done)
            if loss is not None:
                losses.append(loss)

            episode_reward += float(reward)
            state = next_state

        rewards.append(episode_reward)

        if (episode + 1) % log_every == 0:
            avg_reward = float(np.mean(rewards[-log_every:]))
            if losses:
                recent_losses = losses[-min(len(losses), log_every) :]
                avg_loss = float(np.mean(recent_losses))
                print(
                    f"episode {episode + 1}/{num_episodes} "
                    f"avg_reward {avg_reward:.2f} "
                    f"avg_loss {avg_loss:.4f}"
                )
            else:
                print(
                    f"episode {episode + 1}/{num_episodes} "
                    f"avg_reward {avg_reward:.2f} "
                    f"avg_loss N/A"
                )

    fig, (ax_reward, ax_loss) = plt.subplots(2, 1, figsize=(10, 8))
    ax_reward.plot(rewards)
    ax_reward.set_title("Episode reward")
    ax_reward.set_xlabel("Episode")
    ax_reward.set_ylabel("Reward")

    if losses:
        ax_loss.plot(losses)
        ax_loss.set_title("Training loss")
        ax_loss.set_xlabel("Update step")
        ax_loss.set_ylabel("Huber loss")
    else:
        ax_loss.set_visible(False)

    plt.tight_layout()
    plt.show()
    env.close()
