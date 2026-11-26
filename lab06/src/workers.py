"""Task 3: vary DataLoader num_workers in [0, 1, 2, 4, 8] (Lab 3 torchvision pipeline).

For each value, one epoch is measured three ways:
  loader_only_s - iterate the DataLoader and do nothing (how fast can data arrive?)
  train_epoch_s - full training epoch (forward, backward, step)
  startup_s     - time until the first batch arrives (spawning workers on Windows)
The training loop cannot be faster than max(loader time, compute time); the
compute-only time is measured once with the in-memory data path.
"""
import csv
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import RESULTS, get_datasets, make_loader, set_seeds  # noqa: E402
from model import build_model  # noqa: E402

WORKERS = [0, 1, 2, 4, 8]
BATCH = 128


def loader_epoch(loader):
    t0 = time.perf_counter()
    it = iter(loader)
    next(it)
    startup = time.perf_counter() - t0
    for _ in it:
        pass
    return time.perf_counter() - t0, startup


def train_epoch(loader):
    set_seeds(42)
    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    t0 = time.perf_counter()
    for x, y in loader:
        opt.zero_grad(set_to_none=True)
        loss_fn(model(x), y).backward()
        opt.step()
    return time.perf_counter() - t0


def persistent_second_epoch(ds, w):
    """Two epochs with persistent_workers=True; return the time of the second (workers already up)."""
    if w == 0:
        return None
    loader = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=w,
                                         persistent_workers=True, generator=torch.Generator().manual_seed(42))
    set_seeds(42)
    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    times = []
    for _ in range(2):
        t0 = time.perf_counter()
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            loss_fn(model(x), y).backward()
            opt.step()
        times.append(time.perf_counter() - t0)
    del loader
    return times[1]


def main():
    tv_train, _, _ = get_datasets("torchvision")
    mem_train, _, _ = get_datasets("memory")
    compute_only = train_epoch(make_loader(mem_train, BATCH, True, 0, torch.Generator().manual_seed(42)))
    print(f"compute only (in-memory data): {compute_only:.1f}s", flush=True)
    rows = []
    for w in WORKERS:
        loader = make_loader(tv_train, BATCH, True, w, torch.Generator().manual_seed(42))
        lo, startup = loader_epoch(loader)
        tr = train_epoch(loader)
        pers = persistent_second_epoch(tv_train, w)
        rows.append({"num_workers": w, "loader_only_s": round(lo, 2), "startup_s": round(startup, 2),
                     "loader_steady_state_s": round(lo - startup, 2),
                     "train_epoch_s": round(tr, 2),
                     "train_epoch_persistent_workers_s": round(pers, 2) if pers else round(tr, 2),
                     "compute_only_s": round(compute_only, 2),
                     "train_samples_per_s": round(len(tv_train) / tr, 0),
                     "bottleneck": "data loading" if (lo - startup) > compute_only else "compute"})
        print(rows[-1], flush=True)
    with open(RESULTS / "num_workers.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    plot()


def plot():
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(RESULTS / "num_workers.csv")
    ws = list(df.num_workers)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ws, df.train_epoch_s, "o-", label="training epoch, workers re-spawned each epoch")
    ax.plot(ws, df.train_epoch_persistent_workers_s, "o-", label="training epoch, persistent workers (2nd epoch)")
    ax.plot(ws, df.loader_only_s, "s--", label="data loader only (incl. worker start)")
    ax.plot(ws, df.startup_s, "x:", label="worker start-up (time to first batch)")
    ax.axhline(df.compute_only_s[0], color="gray", linestyle=":", label="compute only (in-memory data)")
    ax.set_xlabel("num_workers")
    ax.set_ylabel("seconds per epoch (55k images, batch 128)")
    ax.set_xticks(ws)
    ax.set_title("Fashion-MNIST CNN: DataLoader workers")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "num_workers.png", dpi=150)


if __name__ == "__main__":
    plot() if "--plot" in sys.argv else main()
