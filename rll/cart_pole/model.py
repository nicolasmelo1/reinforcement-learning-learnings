import torch.nn as nn


class LinearModel(nn.Module):
    def __init__(self, num_of_features: int, num_of_outputs: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_of_features, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, num_of_outputs),
        )

    def forward(self, x):
        return self.net(x)
