"""Task 2: magnitude pruning of the baseline.

Unstructured (weights of conv1, conv2, fc1, fc2; biases kept):
  - rank weights by |w|
  - global:    one threshold over all prunable weights -> layers get different sparsity
  - per layer: the same fraction removed from every layer
  - sparsity targets [0, 0.25, 0.5, 0.75, 0.9, 0.95]
  - accuracy right after pruning (one-shot) and after 3 epochs of fine-tuning with
    the mask fixed (pruned weights and their gradients stay zero)
Structured: remove whole conv filters with the smallest L2 norm, 10/25/50% of the
filters of conv1 and of conv2. The network is physically rebuilt with fewer
channels (conv2 loses the matching input channels, fc1 the matching 49 inputs per
removed channel), then fine-tuned 3 epochs.
"""
import csv
import json

import torch

from common import (PRUNABLE, RESULTS, BigCNN, apply_masks, evaluate, get_data, load_model, n_nonzero, n_params,
                    save_model, set_seeds, train_epochs)

SPARSITIES = [0, 0.25, 0.5, 0.75, 0.9, 0.95]
FILTER_FRACTIONS = [0.10, 0.25, 0.50]
FT_EPOCHS = 3


def magnitude_masks(model, sparsity, scope):
    weights = {n: getattr(model, n).weight.detach() for n in PRUNABLE}
    masks = {}
    if sparsity == 0:
        return {n: torch.ones_like(w) for n, w in weights.items()}
    if scope == "global":
        all_abs = torch.cat([w.abs().flatten() for w in weights.values()])
        k = int(sparsity * all_abs.numel())
        thr = all_abs.kthvalue(k).values
        for n, w in weights.items():
            masks[n] = (w.abs() > thr).float()
    else:  # per layer
        for n, w in weights.items():
            k = int(sparsity * w.numel())
            thr = w.abs().flatten().kthvalue(k).values
            masks[n] = (w.abs() > thr).float()
    return masks


def layer_sparsity(masks):
    return {n: round(1 - m.mean().item(), 4) for n, m in masks.items()}


def structured_prune(base, frac):
    """Remove the fraction `frac` of filters with the smallest L2 norm from conv1 and conv2."""
    keep1 = base.conv1.weight.detach().flatten(1).norm(dim=1).argsort(descending=True)[: round(base.c1 * (1 - frac))]
    keep2 = base.conv2.weight.detach().flatten(1).norm(dim=1).argsort(descending=True)[: round(base.c2 * (1 - frac))]
    keep1, keep2 = keep1.sort().values, keep2.sort().values
    small = BigCNN(len(keep1), len(keep2), base.hidden)
    with torch.no_grad():
        small.conv1.weight.copy_(base.conv1.weight[keep1])
        small.conv1.bias.copy_(base.conv1.bias[keep1])
        small.conv2.weight.copy_(base.conv2.weight[keep2][:, keep1])
        small.conv2.bias.copy_(base.conv2.bias[keep2])
        # fc1 input index = channel * 49 + position
        cols = (keep2[:, None] * 49 + torch.arange(49)[None, :]).flatten()
        small.fc1.weight.copy_(base.fc1.weight[:, cols])
        small.fc1.bias.copy_(base.fc1.bias)
        small.fc2.load_state_dict(base.fc2.state_dict())
    return small


def main():
    _, val, test = get_data()
    base = load_model("baseline")
    total_prunable = sum(getattr(base, n).weight.numel() for n in PRUNABLE)
    rows = []
    for scope in ("global", "layer"):
        for s in SPARSITIES:
            set_seeds()
            model = load_model("baseline")
            masks = magnitude_masks(model, s, scope)
            apply_masks(model, masks)
            one_shot = evaluate(model, test)
            train_epochs(model, FT_EPOCHS, masks=masks)
            pruned_w = sum(int((m == 0).sum()) for m in masks.values())
            rows.append({"method": f"unstructured {scope}", "target": s,
                         "weight_sparsity": round(pruned_w / total_prunable, 4),
                         "param_sparsity_all": round(1 - n_nonzero(model) / n_params(model), 4),
                         "params_total": n_params(model), "params_nonzero": n_nonzero(model),
                         "test_acc_one_shot": round(one_shot, 4), "test_acc_finetuned": round(evaluate(model, test), 4),
                         "val_acc_finetuned": round(evaluate(model, val), 4),
                         "layer_sparsity": json.dumps(layer_sparsity(masks))})
            print(rows[-1], flush=True)
            if scope == "global" and s in (0.9, 0.95):
                save_model(model, f"pruned_global_{int(s * 100)}", sparsity=s)
    for frac in FILTER_FRACTIONS:
        set_seeds()
        model = structured_prune(base, frac)
        one_shot = evaluate(model, test)
        train_epochs(model, FT_EPOCHS)
        rows.append({"method": "structured filters (L2)", "target": frac,
                     "weight_sparsity": round(1 - sum(getattr(model, n).weight.numel() for n in PRUNABLE)
                                              / total_prunable, 4),
                     "param_sparsity_all": round(1 - n_params(model) / n_params(base), 4),
                     "params_total": n_params(model), "params_nonzero": n_nonzero(model),
                     "test_acc_one_shot": round(one_shot, 4), "test_acc_finetuned": round(evaluate(model, test), 4),
                     "val_acc_finetuned": round(evaluate(model, val), 4),
                     "layer_sparsity": json.dumps({"conv1_filters": model.c1, "conv2_filters": model.c2})})
        print(rows[-1], flush=True)
        save_model(model, f"structured_{int(frac * 100)}", filter_fraction=frac)

    with open(RESULTS / "pruning.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    plot()


def plot():
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(RESULTS / "pruning.csv")
    dense_acc = df.test_acc_finetuned[0]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    styles = {"unstructured global": ("o", "C0"), "unstructured layer": ("s", "C1"),
              "structured filters (L2)": ("^", "C2")}
    for ax, (ylo, title) in zip(axes, [(0.0, "full range"), (0.84, "zoom")]):
        for method, (mk, c) in styles.items():
            rs = df[df.method == method]
            xs, ft, os_ = list(rs.weight_sparsity), list(rs.test_acc_finetuned), list(rs.test_acc_one_shot)
            if method.startswith("structured"):
                xs, ft, os_ = [0.0] + xs, [dense_acc] + ft, [dense_acc] + os_
            ax.plot(xs, ft, mk + "-", color=c, label=f"{method}, fine-tuned 3 epochs")
            ax.plot(xs, os_, mk + ":", color=c, alpha=0.45, label=f"{method}, one-shot (no fine-tuning)")
        ax.axhline(dense_acc, color="gray", lw=0.8, ls="--")
        ax.set_ylim(ylo, 0.935)
        ax.set_xlabel("fraction of prunable weights removed")
        ax.set_ylabel("test accuracy")
        ax.set_title(f"Magnitude pruning of the 963k-parameter CNN ({title})")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS / "sparsity_curves.png", dpi=150)


if __name__ == "__main__":
    import sys
    plot() if "--plot" in sys.argv else main()
