"""Step 6: training loop over learning rates x widths, loss curves and test accuracy."""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import RESULTS, SEED, load_data, set_seeds
from nn import backward, cross_entropy, forward, init_params, predict, sgd_step

LEARNING_RATES = [0.001, 0.01, 0.1]
WIDTHS = [16, 64]
EPOCHS = 50
BATCH = 32


def train(width, lr, X, Y, X_test, y_test):
    rng = np.random.default_rng(SEED)
    params = init_params(width, rng=np.random.default_rng(SEED))
    history = []
    n = X.shape[0]
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(n)  # shuffle every epoch
        losses = []
        for start in range(0, n, BATCH):
            idx = order[start:start + BATCH]
            P, cache = forward(params, X[idx])
            losses.append(cross_entropy(P, Y[idx]) * len(idx))
            sgd_step(params, backward(params, cache, Y[idx]), lr)
        epoch_loss = sum(losses) / n
        history.append(epoch_loss)
        if epoch == 1 or epoch % 10 == 0:
            print(f"  W={width:>2} lr={lr:<5} epoch {epoch:>2}: train loss {epoch_loss:.4f}")
    test_acc = float((predict(params, X_test) == y_test).mean())
    return history, test_acc


def main():
    set_seeds()
    X_train, X_test, y_train, y_test, Y_train, _ = load_data()
    results, curves = [], {}
    for width in WIDTHS:
        for lr in LEARNING_RATES:
            history, acc = train(width, lr, X_train, Y_train, X_test, y_test)
            curves[(width, lr)] = history
            results.append({"width": width, "lr": lr, "final_train_loss": round(history[-1], 4),
                            "test_accuracy": round(acc, 4)})
            print(f"W={width} lr={lr}: final loss {history[-1]:.4f}, test accuracy {acc:.4f}")

    with open(RESULTS / "training_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with open(RESULTS / "loss_history.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch"] + [f"W{w}_lr{lr}" for (w, lr) in curves])
        for e in range(EPOCHS):
            writer.writerow([e + 1] + [round(h[e], 6) for h in curves.values()])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, width in zip(axes, WIDTHS):
        for lr in LEARNING_RATES:
            ax.plot(range(1, EPOCHS + 1), curves[(width, lr)], label=f"lr={lr}")
        ax.axhline(np.log(10), color="grey", ls="--", lw=0.8, label="ln(10)")
        ax.set_title(f"Hidden width W={width}")
        ax.set_xlabel("epoch")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("mean training cross-entropy (log scale)")
    fig.suptitle("Digits MLP 64-W-W-10, mini-batch 32, 50 epochs")
    fig.tight_layout()
    fig.savefig(RESULTS / "loss_curves.png", dpi=150)


if __name__ == "__main__":
    main()
