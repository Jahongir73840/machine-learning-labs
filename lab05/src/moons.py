"""Task 5: train 2 -> 8 (ReLU) -> 1 (sigmoid) with BCE on make_moons,
once with the scalar engine and once with PyTorch, from identical initial weights.

Protocol: make_moons(200, noise=0.1, seed 42), full-batch gradient descent,
lr 0.5, 100 epochs. Each implementation is trained 5 times from the same
initial weights; the median wall-clock time is reported.
PyTorch is run twice: float64 (to match the engine number-for-number) and
float32 with nn.Module + torch.optim (the usual way).
"""
import csv
import json
import statistics
import time

import numpy as np
import torch
from sklearn.datasets import make_moons
from torch import nn

from common import RESULTS, SEED, set_seeds
from engine import Value, vsum, zero_grad

N_SAMPLES, HIDDEN, EPOCHS, LR, RUNS = 200, 8, 100, 0.5, 5


def init_weights():
    rng = np.random.default_rng(SEED)
    return {
        "W1": rng.normal(0, np.sqrt(2 / 2), (2, HIDDEN)),
        "b1": np.zeros(HIDDEN),
        "W2": rng.normal(0, np.sqrt(1 / HIDDEN), (HIDDEN, 1)),
        "b2": np.zeros(1),
    }


# ------------------------------------------------------------------ scalar engine
class EngineMLP:
    def __init__(self, w):
        self.W1 = [[Value(w["W1"][i, j]) for j in range(HIDDEN)] for i in range(2)]
        self.b1 = [Value(x) for x in w["b1"]]
        self.W2 = [Value(w["W2"][j, 0]) for j in range(HIDDEN)]
        self.b2 = Value(w["b2"][0])

    def parameters(self):
        return [v for row in self.W1 for v in row] + self.b1 + self.W2 + [self.b2]

    def __call__(self, x):
        h = [(self.W1[0][j] * x[0] + self.W1[1][j] * x[1] + self.b1[j]).relu() for j in range(HIDDEN)]
        z = vsum([self.W2[j] * h[j] for j in range(HIDDEN)]) + self.b2
        return z.sigmoid()


def bce(p, y):
    return -(y * p.log() + (1 - y) * (1 - p).log())


def train_engine(X, y, w):
    model = EngineMLP(w)
    params = model.parameters()
    losses = []
    for _ in range(EPOCHS):
        loss = vsum([bce(model(xi), yi) for xi, yi in zip(X, y)]) * (1.0 / len(X))
        zero_grad(params)
        loss.backward()
        for p in params:
            p.data -= LR * p.grad
        losses.append(loss.data)
    preds = [model(xi).data > 0.5 for xi in X]
    return losses, float(np.mean(np.array(preds) == y))


# ------------------------------------------------------------------------ PyTorch
def train_torch64(X, y, w):
    Xt, yt = torch.tensor(X), torch.tensor(y, dtype=torch.float64)
    P = {k: torch.tensor(v, requires_grad=True) for k, v in w.items()}
    losses = []
    for _ in range(EPOCHS):
        p = torch.sigmoid(torch.relu(Xt @ P["W1"] + P["b1"]) @ P["W2"] + P["b2"]).squeeze(1)
        loss = -(yt * torch.log(p) + (1 - yt) * torch.log(1 - p)).mean()
        for t in P.values():
            t.grad = None
        loss.backward()
        with torch.no_grad():
            for t in P.values():
                t -= LR * t.grad
        losses.append(loss.item())
    with torch.no_grad():
        p = torch.sigmoid(torch.relu(Xt @ P["W1"] + P["b1"]) @ P["W2"] + P["b2"]).squeeze(1)
    return losses, float(((p > 0.5).double() == yt).double().mean())


def train_torch32(X, y, w):
    model = nn.Sequential(nn.Linear(2, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor(w["W1"].T))
        model[0].bias.copy_(torch.tensor(w["b1"]))
        model[2].weight.copy_(torch.tensor(w["W2"].T))
        model[2].bias.copy_(torch.tensor(w["b2"]))
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    loss_fn = nn.BCELoss()
    losses = []
    for _ in range(EPOCHS):
        loss = loss_fn(torch.sigmoid(model(Xt)).squeeze(1), yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    with torch.no_grad():
        acc = ((torch.sigmoid(model(Xt)).squeeze(1) > 0.5).float() == yt).float().mean().item()
    return losses, acc


def timed(fn, *args):
    times, out = [], None
    for _ in range(RUNS):
        t0 = time.perf_counter()
        out = fn(*args)
        times.append(time.perf_counter() - t0)
    return out, times


def main():
    set_seeds()
    torch.set_num_threads(1)  # tiny tensors: extra threads only add overhead; single-core comparison is fairer
    X, y = make_moons(N_SAMPLES, noise=0.1, random_state=SEED)
    w = init_weights()
    fn_torch32 = train_torch32
    train_torch32(X, y, w)  # warm-up (first PyTorch call pays one-off initialisation)
    train_torch64(X, y, w)

    rows, curves = [], {}
    for name, fn in [("scalar engine (Python)", train_engine),
                     ("PyTorch float64, manual tensors", train_torch64),
                     ("PyTorch float32, nn.Module + SGD", fn_torch32)]:
        (losses, acc), times = timed(fn, X, y, w)
        curves[name] = losses
        rows.append({"implementation": name, "median_s": round(statistics.median(times), 5),
                     "min_s": round(min(times), 5), "max_s": round(max(times), 5),
                     "ms_per_epoch": round(1000 * statistics.median(times) / EPOCHS, 4),
                     "final_loss": round(losses[-1], 8), "train_accuracy": round(acc, 4)})
        print(rows[-1])
    base = rows[0]["median_s"]
    for r in rows:
        r["speedup_vs_engine"] = round(base / r["median_s"], 1)
    diff = max(abs(a - b) for a, b in zip(curves[rows[0]["implementation"]], curves[rows[1]["implementation"]]))
    with open(RESULTS / "moons_timing.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with open(RESULTS / "moons_curves.json", "w") as f:
        json.dump({"max_abs_loss_diff_engine_vs_torch64": diff, "setup": {
            "n_samples": N_SAMPLES, "noise": 0.1, "hidden": HIDDEN, "epochs": EPOCHS, "lr": LR,
            "runs": RUNS, "torch_threads": 1}, "loss_curves": curves}, f, indent=1)
    print(f"max |loss_engine - loss_torch64| over all epochs = {diff:.2e}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, ls in curves.items():
        ax.plot(range(1, EPOCHS + 1), ls, label=name, linestyle="--" if "64" in name else "-")
    ax.set_xlabel("epoch (full batch)")
    ax.set_ylabel("BCE loss")
    ax.set_title("make_moons, 2-8-1: engine vs PyTorch")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "moons_loss.png", dpi=150)


if __name__ == "__main__":
    main()
