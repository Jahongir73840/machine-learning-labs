"""Best model from Lab 3: the CNN (89.6% test accuracy, 20,490 parameters)."""
from torch import nn


class CNN(nn.Module):
    """Conv(1,16,3,p1)-ReLU-MaxPool2 -> Conv(16,32,3,p1)-ReLU-MaxPool2 -> Flatten -> Linear(1568,10)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10),
        )

    def forward(self, x):
        return self.net(x)


def build_model(name="cnn"):
    if name != "cnn":
        raise ValueError(name)
    return CNN()
