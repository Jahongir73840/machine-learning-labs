"""Step 4: train each model for 5 epochs with Adam(lr=1e-3), batch 128; record test accuracy."""
import csv
import time

import torch
from torch import nn

from data import RESULTS, get_loaders, set_seeds
from models import build_models

EPOCHS = 5
LR = 1e-3


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = total = 0
    for x, y in loader:
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total


def train_one(name, model, train_loader, val_loader, test_loader):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    t0 = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running, n = 0.0, 0
        for x, y in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * y.numel()
            n += y.numel()
        val_acc = evaluate(model, val_loader)
        history.append({"model": name, "epoch": epoch, "train_loss": round(running / n, 4),
                        "val_accuracy": round(val_acc, 4)})
        print(f"{name} epoch {epoch}: loss {running / n:.4f}, val acc {val_acc:.4f}")
    train_time = time.perf_counter() - t0
    test_acc = evaluate(model, test_loader)
    print(f"{name}: test accuracy {test_acc:.4f} ({train_time:.1f} s)")
    return history, test_acc, train_time


def main():
    train_loader, val_loader, test_loader = get_loaders()
    results, history = [], []
    for name in ("MLP", "CNN", "Attention"):
        set_seeds()  # same initial RNG state for each model
        model = build_models()[name]
        h, acc, t = train_one(name, model, train_loader, val_loader, test_loader)
        history += h
        results.append({"model": name, "test_accuracy": round(acc, 4),
                        "final_val_accuracy": h[-1]["val_accuracy"], "train_time_s": round(t, 1)})
        torch.save(model.state_dict(), RESULTS / f"{name.lower()}.pt")

    with open(RESULTS / "accuracy.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with open(RESULTS / "training_history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


if __name__ == "__main__":
    main()
