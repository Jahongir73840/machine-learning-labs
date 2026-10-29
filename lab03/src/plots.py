"""Step 5: accuracy vs parameters and accuracy vs latency."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data import RESULTS

COLORS = {"MLP": "#1f77b4", "CNN": "#2ca02c", "Attention": "#d62728"}


def main():
    df = pd.read_csv(RESULTS / "cost.csv").merge(pd.read_csv(RESULTS / "accuracy.csv"), on="model")
    df.to_csv(RESULTS / "tradeoff_table.csv", index=False)
    print(df.to_string(index=False))

    panels = [
        ("params_torchinfo", "parameters", False),
        ("latency_b1_ms", "latency, batch 1 (ms, median of 100)", False),
        ("latency_b128_ms", "latency, batch 128 (ms, median of 20)", False),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, (col, label, _) in zip(axes, panels):
        for _, r in df.iterrows():
            ax.scatter(r[col], r["test_accuracy"], s=90, color=COLORS[r["model"]])
            ax.annotate(r["model"], (r[col], r["test_accuracy"]), textcoords="offset points", xytext=(6, 6))
        ax.set_xlabel(label)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy")
    fig.suptitle("Fashion-MNIST, 5 epochs Adam 1e-3: accuracy vs cost")
    fig.tight_layout()
    fig.savefig(RESULTS / "tradeoffs.png", dpi=150)

    for col, fname, label in [("params_torchinfo", "accuracy_vs_params.png", "parameters"),
                              ("latency_b1_ms", "accuracy_vs_latency.png", "latency, batch 1 (ms)")]:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for _, r in df.iterrows():
            ax.scatter(r[col], r["test_accuracy"], s=90, color=COLORS[r["model"]])
            ax.annotate(r["model"], (r[col], r["test_accuracy"]), textcoords="offset points", xytext=(6, 6))
        ax.set_xlabel(label)
        ax.set_ylabel("test accuracy")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(RESULTS / fname, dpi=150)


if __name__ == "__main__":
    main()
