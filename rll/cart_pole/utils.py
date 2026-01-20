import itertools
from dataclasses import dataclass, field


@dataclass
class Hyperparameter:
    alpha: float = 0.1
    gamma: float = 0.9
    num_of_envs: int = 4
    num_of_episodes: int = 1000

    def episilon_decay_builder(
        self, decay_end: float, start: float = 0.5, end: float = 0.01
    ):
        def episilon_decay(ep: float):
            if ep >= decay_end:
                return end
            return start + (end - start) * (ep / decay_end)

        return episilon_decay


@dataclass
class Hyperparameters:
    gamma: list[float] = field(default_factory=lambda: [0.9])
    alpha: list[float] = field(default_factory=lambda: [0.1])
    num_of_envs: list[int] = field(default_factory=lambda: [4])
    num_of_episodes: list[int] = field(default_factory=lambda: [1000])

    def get_hyperparameter(self):
        combinations = itertools.product(
            self.alpha, self.gamma, self.num_of_envs, self.num_of_episodes
        )
        return [
            Hyperparameter(
                alpha=combination[0],
                gamma=combination[1],
                num_of_envs=combination[2],
                num_of_episodes=combination[3],
            )
            for combination in combinations
        ]
