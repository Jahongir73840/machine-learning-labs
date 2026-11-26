"""Task 2: profile one training epoch with torch.profiler.

Each phase of a step is wrapped in record_function, so the profiler attributes
its CPU time to: data_loading (next(iterator): sampling, PIL decode, ToTensor,
Normalize, collate), forward, backward, optimizer_step.
Profiled for both data paths: the Lab 3 torchvision pipeline and the in-memory one.
num_workers=0, so data loading happens in the profiled process.
"""
import csv
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, record_function

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import RESULTS, get_datasets, make_loader, set_seeds  # noqa: E402
from model import build_model  # noqa: E402

PHASES = ["data_loading", "forward", "backward", "optimizer_step"]


def profiled_epoch(mode, batch_size=128):
    set_seeds(42)
    train_ds, _, _ = get_datasets(mode)
    loader = make_loader(train_ds, batch_size, True, 0, torch.Generator().manual_seed(42))
    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    wall = dict.fromkeys(PHASES, 0.0)
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        t_epoch = time.perf_counter()
        it = iter(loader)
        while True:
            t0 = time.perf_counter()
            with record_function("data_loading"):
                try:
                    x, y = next(it)
                except StopIteration:
                    break
            t1 = time.perf_counter()
            with record_function("forward"):
                loss = loss_fn(model(x), y)
            t2 = time.perf_counter()
            with record_function("backward"):
                opt.zero_grad(set_to_none=True)
                loss.backward()
            t3 = time.perf_counter()
            with record_function("optimizer_step"):
                opt.step()
            t4 = time.perf_counter()
            for k, a, b in zip(PHASES, (t0, t1, t2, t3), (t1, t2, t3, t4)):
                wall[k] += b - a
        t_epoch = time.perf_counter() - t_epoch

    prof_ms = {e.key: e.cpu_time_total / 1000 for e in prof.key_averages() if e.key in PHASES}
    table = prof.key_averages().table(sort_by="cpu_time_total", row_limit=25)
    (RESULTS / f"profile_{mode}_top_ops.txt").write_text(table, encoding="utf-8")
    total_prof = sum(prof_ms.values())
    rows = []
    for k in PHASES:
        rows.append({"data_mode": mode, "phase": k, "profiler_cpu_ms": round(prof_ms.get(k, 0), 1),
                     "share_percent": round(100 * prof_ms.get(k, 0) / total_prof, 1),
                     "wall_ms_perf_counter": round(1000 * wall[k], 1)})
    rows.append({"data_mode": mode, "phase": "epoch total (wall)", "profiler_cpu_ms": round(total_prof, 1),
                 "share_percent": 100.0, "wall_ms_perf_counter": round(1000 * t_epoch, 1)})
    return rows


def main():
    rows = []
    for mode in ("torchvision", "memory"):
        rows += profiled_epoch(mode)
        for r in rows[-5:]:
            print(r)
    with open(RESULTS / "profile_breakdown.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3))
    colors = ["#999999", "#1f77b4", "#d62728", "#2ca02c"]
    for i, mode in enumerate(("torchvision", "memory")):
        left = 0
        for phase, c in zip(PHASES, colors):
            r = next(r for r in rows if r["data_mode"] == mode and r["phase"] == phase)
            sec = r["wall_ms_perf_counter"] / 1000
            ax.barh(i, sec, left=left, color=c, label=phase if i == 0 else None)
            if sec > 0.8:
                ax.text(left + sec / 2, i, f"{r['share_percent']:.0f}%", ha="center", va="center", color="white")
            left += sec
    ax.set_yticks([0, 1], ["torchvision\n(Lab 3 pipeline)", "in-memory\ntensors"])
    ax.set_xlabel("seconds per epoch (batch 128, num_workers=0)")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.25))
    fig.tight_layout()
    fig.savefig(RESULTS / "profile_breakdown.png", dpi=150)


if __name__ == "__main__":
    main()
