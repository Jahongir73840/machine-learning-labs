"""The three Fashion-MNIST architectures from the Lab 3 specification."""
import torch
from torch import nn


class MLP(nn.Module):
    """Flatten 784 -> Linear 256 -> ReLU -> Linear 128 -> ReLU -> Linear 10."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    """Conv(1,16,3,p1)-ReLU-MaxPool2 -> Conv(16,32,3,p1)-ReLU-MaxPool2 -> Flatten -> Linear(32*7*7,10)."""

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


class PatchEmbed(nn.Module):
    """Split 28x28 into 16 non-overlapping 7x7 patches and project each to d_model."""

    def __init__(self, patch=7, d_model=64):
        super().__init__()
        self.patch = patch
        self.proj = nn.Linear(patch * patch, d_model)

    def forward(self, x):  # x: (B, 1, 28, 28)
        p = self.patch
        x = x.unfold(2, p, p).unfold(3, p, p)  # (B, 1, 4, 4, 7, 7)
        x = x.reshape(x.shape[0], -1, p * p)  # (B, 16, 49)
        return self.proj(x)


class AttentionNet(nn.Module):
    """16 patches of 7x7 -> Linear to 64 -> 2 Transformer encoder layers -> mean pool -> Linear 64->10.

    A learnable positional embedding (16 x 64) is added after the projection;
    without it self-attention is permutation invariant and cannot know where a
    patch came from.
    """

    def __init__(self, d_model=64, nhead=4, dim_feedforward=128, num_layers=2):
        super().__init__()
        self.embed = PatchEmbed(7, d_model)
        self.pos = nn.Parameter(torch.zeros(1, 16, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=0.0, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 10)

    def forward(self, x):
        h = self.embed(x) + self.pos
        h = self.encoder(h)
        return self.head(h.mean(dim=1))


def build_models():
    return {"MLP": MLP(), "CNN": CNN(), "Attention": AttentionNet()}
