"""Shared pieces for Lab 7: data, models, training, evaluation, size and latency.

Data: Fashion-MNIST, same split as Labs 3 and 6 (55k train / 5k val / 10k test,
random_split seed 42), normalised once into in-memory tensors (Lab 6 showed the
per-sample PIL pipeline is the bottleneck).
"""
import io
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets

SEED = 42
LAB_DIR = Path(__file__).resolve().parents[1]
REPO = LAB_DIR.parent
DATA = REPO / "data"
RESULTS = LAB_DIR / "results"
MODELS = RESULTS / "models"
MODELS.mkdir(parents=True, exist_ok=True)
MEAN, STD = 0.2860, 0.3530


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _tensors(train):
    ds = datasets.FashionMNIST(root=str(DATA), train=train, download=True)
    x = ds.data.float().div(255.0).sub(MEAN).div(STD).unsqueeze(1).contiguous()
    return x, ds.targets.clone()


_CACHE = {}


def get_data():
    """Returns (train_ds, val_ds, test_ds) as TensorDataset-backed datasets."""
    if not _CACHE:
        x, y = _tensors(True)
        full = TensorDataset(x, y)
        train, val = random_split(full, [55_000, 5_000], generator=torch.Generator().manual_seed(SEED))
        # materialise the subsets as contiguous tensors (fast indexing)
        tr_idx, va_idx = torch.tensor(train.indices), torch.tensor(val.indices)
        _CACHE["train"] = TensorDataset(x[tr_idx], y[tr_idx])
        _CACHE["val"] = TensorDataset(x[va_idx], y[va_idx])
        xt, yt = _tensors(False)
        _CACHE["test"] = TensorDataset(xt, yt)
    return _CACHE["train"], _CACHE["val"], _CACHE["test"]


def train_loader(batch=128, seed=SEED):
    return DataLoader(get_data()[0], batch_size=batch, shuffle=True,
                      generator=torch.Generator().manual_seed(seed))


# ------------------------------------------------------------------------- models
class BigCNN(nn.Module):
    """Oversized baseline (~1M params). c1, c2 = conv channels (changed by structured pruning).

    Conv(1,c1,3,p1)-ReLU-MaxPool2 -> Conv(c1,c2,3,p1)-ReLU-MaxPool2 -> Flatten(c2*7*7)
    -> Linear(c2*49, 300)-ReLU -> Linear(300, 10)
    """

    def __init__(self, c1=32, c2=64, hidden=300):
        super().__init__()
        self.c1, self.c2, self.hidden = c1, c2, hidden
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(c2 * 49, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        return self.fc2(self.relu(self.fc1(x)))


class StudentCNN(nn.Module):
    """~100k params: Conv(1,16)-pool -> Conv(16,32)-pool -> Linear(1568,64)-ReLU -> Linear(64,10)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(32 * 49, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        return self.fc2(self.relu(self.fc1(x)))


PRUNABLE = ("conv1", "conv2", "fc1", "fc2")  # weights only; biases are kept dense


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def n_nonzero(model):
    return sum(int((p != 0).sum()) for p in model.parameters())


def flops_per_sample(model, count_nonzero=False):
    """FLOPs = 2 x MACs of convs and linears (pool/ReLU ignored). With count_nonzero,
    only MACs with a non-zero weight are counted (what an ideal sparse kernel would do)."""
    total = 0
    sizes = {"conv1": 28 * 28, "conv2": 14 * 14}
    for name in PRUNABLE:
        w = getattr(model, name).weight
        macs_per_pos = int((w != 0).sum()) if count_nonzero else w.numel()
        total += 2 * macs_per_pos * sizes.get(name, 1)
    return total


# ------------------------------------------------------------------- train / eval
@torch.no_grad()
def evaluate(model, ds, batch=1000):
    model.eval()
    correct = 0
    for x, y in DataLoader(ds, batch_size=batch):
        correct += (model(x).argmax(1) == y).sum().item()
    return correct / len(ds)


def train_epochs(model, epochs, lr=1e-3, masks=None, loss_fn=None, seed=SEED, log=None):
    """Adam training. If masks are given, pruned weights stay exactly zero (mask fixed):
    gradients of pruned weights are zeroed and the mask is re-applied after each step."""
    loss_fn = loss_fn or (lambda out, x, y: nn.functional.cross_entropy(out, y))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = train_loader(seed=seed)
    for ep in range(epochs):
        model.train()
        t0, total, n = time.perf_counter(), 0.0, 0
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), x, y)
            loss.backward()
            if masks:
                for name, m in masks.items():
                    getattr(model, name).weight.grad.mul_(m)
            opt.step()
            if masks:
                apply_masks(model, masks)
            total += loss.item() * y.numel()
            n += y.numel()
        if log is not None:
            log.append({"epoch": ep + 1, "train_loss": total / n, "seconds": time.perf_counter() - t0})
    return model


@torch.no_grad()
def apply_masks(model, masks):
    for name, m in masks.items():
        getattr(model, name).weight.mul_(m)


# -------------------------------------------------------------------- size / time
def state_dict_bytes(model_or_sd):
    sd = model_or_sd.state_dict() if isinstance(model_or_sd, nn.Module) else model_or_sd
    buf = io.BytesIO()
    torch.save(sd, buf)
    return buf.tell()


def latency_ms(model, batch=1, runs=200, warmup=20):
    model.eval()
    x = torch.randn(batch, 1, 28, 28)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1000


def save_model(model, name, **meta):
    torch.save({"state_dict": model.state_dict(), "arch": type(model).__name__,
                "c1": getattr(model, "c1", None), "c2": getattr(model, "c2", None), **meta}, MODELS / f"{name}.pt")


def load_model(name):
    ck = torch.load(MODELS / f"{name}.pt", weights_only=False)
    model = BigCNN(ck["c1"], ck["c2"]) if ck["arch"] == "BigCNN" else StudentCNN()
    model.load_state_dict(ck["state_dict"])
    return model.eval()
