"""Fashion-MNIST loaders: 55k train / 5k validation / official 10k test, batch 128."""
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

SEED = 42
BATCH = 128
LAB_DIR = Path(__file__).resolve().parents[1]
REPO = LAB_DIR.parent
DATA = REPO / "data"
RESULTS = LAB_DIR / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

TRANSFORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_loaders(batch_size=BATCH):
    full_train = datasets.FashionMNIST(root=str(DATA), train=True, download=True, transform=TRANSFORM)
    test = datasets.FashionMNIST(root=str(DATA), train=False, download=True, transform=TRANSFORM)
    train, val = random_split(full_train, [55_000, 5_000], generator=torch.Generator().manual_seed(SEED))
    g = torch.Generator().manual_seed(SEED)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=g),
        DataLoader(val, batch_size=batch_size),
        DataLoader(test, batch_size=batch_size),
    )
