"""Fashion-MNIST loaders for Lab 6 (same split as Lab 3: 55k train / 5k val / 10k test).

Two data paths, selected by config `data.mode`:
  torchvision - the Lab 3 pipeline: each __getitem__ decodes a PIL image and runs
                ToTensor + Normalize in Python (per sample, on the CPU).
  memory      - the whole split is converted and normalised ONCE into a float32
                tensor; __getitem__ is just indexing. Introduced after profiling
                showed that per-sample transforms dominate the epoch.
"""
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms

LAB_DIR = Path(__file__).resolve().parents[1]
REPO = LAB_DIR.parent
DATA = REPO / "data"
RESULTS = LAB_DIR / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
MEAN, STD = 0.2860, 0.3530


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TensorImages(Dataset):
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def _to_memory(ds):
    x = (ds.data.float().div(255.0).sub(MEAN).div(STD)).unsqueeze(1).contiguous()
    return TensorImages(x, ds.targets.clone())


def _split(full, seed):
    train, val = random_split(full, [55_000, 5_000], generator=torch.Generator().manual_seed(seed))
    return train, val


def get_datasets(mode="torchvision", seed=42):
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])
    full = datasets.FashionMNIST(root=str(DATA), train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(root=str(DATA), train=False, download=True, transform=tf)
    if mode == "memory":
        full, test = _to_memory(full), _to_memory(test)
    elif mode != "torchvision":
        raise ValueError(f"unknown data.mode {mode}")
    train, val = _split(full, seed)
    return train, val, test


def make_loader(ds, batch_size, shuffle, num_workers=0, generator=None):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      generator=generator, persistent_workers=False)


def calibration_subset(train, n, seed):
    idx = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed))[:n]
    return Subset(train, idx.tolist())
