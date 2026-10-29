"""Shared helpers for Lab 1: seeds, data split, model factories, paths."""
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

SEED = 42
LAB_DIR = Path(__file__).resolve().parents[1]
RESULTS = LAB_DIR / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    # torch is not used in this lab; importing it only to seed it would add
    # ~150 MB to the process RSS and distort the memory measurements.
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def load_split():
    """Breast Cancer Wisconsin, 70/30 stratified split, random_state=42."""
    X, y = load_breast_cancer(return_X_y=True)
    return train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)


def make_models():
    return {
        "logreg": lambda: LogisticRegression(max_iter=1000, random_state=SEED),
        "random_forest": lambda: RandomForestClassifier(n_estimators=100, random_state=SEED),
    }
