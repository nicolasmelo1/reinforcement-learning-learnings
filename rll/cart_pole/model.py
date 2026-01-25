import torch.nn as nn


class LinearModel(nn.Module):
    def __init__(self, num_of_features: int, num_of_outputs: int):
        super().__init__()
        self.linear = nn.Linear(num_of_features, num_of_outputs)

    def forward(self, x):
        return self.linear(x)
