"""Tasks 1, 4-7: all studies run through train.py with config overrides (one MLflow run each).

    python lab06/src/studies.py [baseline|batch|schedules|accum|resume|export|all]

batch     - batch size in [32, 64, 128, 256, 512], 5 epochs, Adam 1e-3. Each run is a
            separate process, so its peak working set is not polluted by earlier runs.
schedules - {SGD+momentum 0.9 (lr 0.05), Adam (lr 1e-3)} x {constant, StepLR, Cosine,
            ReduceLROnPlateau}, 10 epochs each (equal budget). Adam+constant = baseline.
accum     - batch 256 vs batch 64 x 4 accumulation steps vs plain batch 64, 5 epochs.
resume    - a run stopped after epoch 3 (separate process exits), resumed from the
            checkpoint in a NEW process up to epoch 6, compared with an uninterrupted run.
export    - MLflow runs -> results/mlflow_runs.csv
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import REPO, RESULTS  # noqa: E402
from train import load_config, train  # noqa: E402

SRC = Path(__file__).resolve().parent
PY = sys.executable
SUMMARIES = RESULTS / "run_summaries"
SUMMARIES.mkdir(parents=True, exist_ok=True)


def run_in_process(overrides):
    cfg = load_config(overrides=overrides)
    s = train(cfg)
    (SUMMARIES / f"{cfg['run_name']}.json").write_text(json.dumps(s, indent=1))
    return s


def run_subprocess(overrides):
    name = next(o.split("=", 1)[1] for o in overrides if o.startswith("run_name="))
    out = SUMMARIES / f"{name}.json"
    subprocess.run([PY, str(SRC / "train.py"), "--set", *overrides, "--summary-json", str(out)],
                   check=True, cwd=REPO)
    return json.loads(out.read_text())


def write_csv(rows, name):
    with open(RESULTS / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as p
    return p


# ---------------------------------------------------------------------------- 4
def batch_study():
    rows = []
    for b in [32, 64, 128, 256, 512]:
        s = run_subprocess([f"run_name=bs_{b}", f"data.batch_size={b}", "train.epochs=5"])
        rows.append({"batch_size": b, "optimizer_steps_per_epoch": s["history"][0]["optimizer_steps"],
                     "throughput_samples_s": round(s["mean_throughput"]),
                     "epoch_time_s": round(sum(h["train_s"] for h in s["history"]) / 5, 2),
                     "rss_before_train_mb": round(s["rss_before_train_mb"], 1),
                     "peak_rss_during_train_mb": round(s["peak_rss_during_train_mb"], 1),
                     "training_memory_mb": round(s["train_memory_increase_mb"], 1),
                     "peak_working_set_process_mb": round(s["peak_memory_mb"], 1),
                     "val_acc_5ep": round(s["final_val_acc"], 4), "test_acc_5ep": round(s["test_acc"], 4)})
        print(rows[-1], flush=True)
    write_csv(rows, "batch_size_study.csv")
    plot_batch()


def plot_batch():
    """Throughput and accuracy from the training runs; memory from mem_probe.py (clean process)."""
    import pandas as pd
    df = pd.read_csv(RESULTS / "batch_size_study.csv")
    probe = RESULTS / "batch_memory_probe.csv"
    if probe.exists():
        df = df.merge(pd.read_csv(probe)[["batch_size", "training_memory_mb", "activations_analytic_mb"]]
                      .rename(columns={"training_memory_mb": "probe_training_memory_mb"}), on="batch_size")
    p = plt()
    fig, axes = p.subplots(1, 3, figsize=(13, 3.8))
    bs = list(df.batch_size)
    axes[0].plot(bs, df.throughput_samples_s, "o-")
    axes[0].set_title("throughput (samples/s)")
    if "probe_training_memory_mb" in df:
        axes[1].plot(bs, df.probe_training_memory_mb, "o-", label="measured (peak RSS increase)")
        axes[1].plot(bs, df.activations_analytic_mb, "s--", label="activations, analytic")
        axes[1].legend(fontsize=8)
    axes[1].set_title("training memory (MB)")
    axes[2].plot(bs, df.test_acc_5ep, "o-")
    axes[2].set_title("test accuracy after 5 epochs")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(bs, [str(b) for b in bs])
        ax.set_xlabel("batch size")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "batch_size_study.png", dpi=150)


# ---------------------------------------------------------------------------- 1, 5
def schedule_study():
    runs = []
    for opt, lr in [("sgd", 0.05), ("adam", 0.001)]:
        for sched in ["none", "step", "cosine", "plateau"]:
            name = "baseline" if (opt, sched) == ("adam", "none") else f"{opt}_{sched}"
            s = run_in_process([f"run_name={name}", f"optim.name={opt}", f"optim.lr={lr}",
                                f"scheduler.name={sched}", "train.epochs=10"])
            runs.append((opt, sched, s))
    rows = []
    for opt, sched, s in runs:
        h = s["history"]
        rows.append({"optimizer": "SGD+momentum 0.9" if opt == "sgd" else "Adam", "initial_lr": h[0]["lr"],
                     "scheduler": {"none": "constant", "step": "StepLR(4, 0.3)", "cosine": "CosineAnnealingLR(10)",
                                   "plateau": "ReduceLROnPlateau(0.3, p=1)"}[sched],
                     "final_lr": h[-1]["lr"], "best_val_acc": round(max(x["val_acc"] for x in h), 4),
                     "final_val_acc": round(h[-1]["val_acc"], 4), "final_train_loss": round(h[-1]["train_loss"], 4),
                     "test_acc": round(s["test_acc"], 4)})
        print(rows[-1])
    write_csv(rows, "schedule_optimizer_study.csv")
    p = plt()
    fig, axes = p.subplots(1, 3, figsize=(15, 4))
    for opt, sched, s in runs:
        h = s["history"]
        ep = [x["epoch"] for x in h]
        ls = "-" if opt == "adam" else "--"
        lab = f"{opt}/{sched}"
        axes[0].plot(ep, [x["val_acc"] for x in h], ls, label=lab)
        axes[1].plot(ep, [x["train_loss"] for x in h], ls, label=lab)
        axes[2].plot(ep, [x["lr"] / h[0]["lr"] for x in h], ls, label=lab)
    for ax, t in zip(axes, ["validation accuracy", "training loss", "lr / initial lr"]):
        ax.set_title(t)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "schedule_optimizer_study.png", dpi=150)


# ---------------------------------------------------------------------------- 6
def accum_study():
    variants = [("bs256", ["data.batch_size=256", "train.grad_accum_steps=1"]),
                ("bs64_accum4", ["data.batch_size=64", "train.grad_accum_steps=4"]),
                ("bs64", ["data.batch_size=64", "train.grad_accum_steps=1"])]
    res = {}
    for name, ov in variants:
        res[name] = run_in_process([f"run_name={name}", "train.epochs=5", *ov])
    rows = []
    for name, s in res.items():
        for h in s["history"]:
            rows.append({"variant": name, "epoch": h["epoch"], "optimizer_steps": h["optimizer_steps"],
                         "train_loss": round(h["train_loss"], 5), "val_loss": round(h["val_loss"], 5),
                         "val_acc": round(h["val_acc"], 4), "train_s": round(h["train_s"], 2)})
    write_csv(rows, "grad_accum_study.csv")
    a, b = res["bs256"]["history"], res["bs64_accum4"]["history"]
    summary = {
        "max_abs_train_loss_diff_bs256_vs_accum": max(abs(x["train_loss"] - y["train_loss"]) for x, y in zip(a, b)),
        "max_abs_val_acc_diff_bs256_vs_accum": max(abs(x["val_acc"] - y["val_acc"]) for x, y in zip(a, b)),
        "test_acc": {k: v["test_acc"] for k, v in res.items()},
    }
    (RESULTS / "grad_accum_summary.json").write_text(json.dumps(summary, indent=1))
    print(summary)
    p = plt()
    fig, axes = p.subplots(1, 2, figsize=(10, 3.8))
    for (name, s), st in zip(res.items(), ["-", "--", ":"]):
        ep = [x["epoch"] for x in s["history"]]
        axes[0].plot(ep, [x["train_loss"] for x in s["history"]], st, marker="o", label=name)
        axes[1].plot(ep, [x["val_acc"] for x in s["history"]], st, marker="o", label=name)
    axes[0].set_title("training loss")
    axes[1].set_title("validation accuracy")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "grad_accum_study.png", dpi=150)


# ---------------------------------------------------------------------------- 7
def resume_study():
    ref = run_subprocess(["run_name=resume_reference", "train.epochs=6"])
    first = subprocess.run([PY, str(SRC / "train.py"), "--set", "run_name=resume_interrupted", "train.epochs=6",
                            "train.stop_after_epoch=3"], cwd=REPO, check=True)
    resumed = run_subprocess(["run_name=resume_interrupted", "train.epochs=6", "train.resume=true"])
    rows = []
    for x, y in zip(ref["history"], resumed["history"]):
        rows.append({"epoch": x["epoch"], "segment": "before interruption" if x["epoch"] <= 3 else "after resume",
                     "train_loss_uninterrupted": x["train_loss"], "train_loss_interrupted_resumed": y["train_loss"],
                     "val_acc_uninterrupted": x["val_acc"], "val_acc_interrupted_resumed": y["val_acc"],
                     "abs_diff_train_loss": abs(x["train_loss"] - y["train_loss"])})
    write_csv(rows, "resume_check.csv")
    print("max abs diff train loss:", max(r["abs_diff_train_loss"] for r in rows), "exit code", first.returncode)
    p = plt()
    fig, ax = p.subplots(figsize=(6, 4))
    ep = [r["epoch"] for r in rows]
    ax.plot(ep, [r["train_loss_uninterrupted"] for r in rows], "o-", lw=3, alpha=0.4, label="uninterrupted")
    ax.plot(ep[:3], [r["train_loss_interrupted_resumed"] for r in rows[:3]], "s--", label="process 1 (stopped)")
    ax.plot(ep[2:], [r["train_loss_interrupted_resumed"] for r in rows[2:]], "^--", label="process 2 (resumed)")
    ax.axvline(3.5, color="gray", ls=":")
    ax.text(3.55, ax.get_ylim()[1] * 0.97, "interrupt", va="top", color="gray")
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "resume_check.png", dpi=150)


def export_mlflow():
    import mlflow
    mlflow.set_tracking_uri((REPO / "lab06" / "mlruns").resolve().as_uri())
    df = mlflow.search_runs(experiment_names=["lab06-fashion-cnn"])
    keep = ["run_id", "tags.mlflow.runName", "status", "start_time"] + \
        [c for c in df.columns if c.startswith("params.") and c.split(".", 1)[1] in {
            "data.mode", "data.batch_size", "optim.name", "optim.lr", "scheduler.name", "train.epochs",
            "train.grad_accum_steps", "seed"}] + \
        [c for c in df.columns if c.startswith("metrics.")]
    df[keep].sort_values("start_time").to_csv(RESULTS / "mlflow_runs.csv", index=False)
    print(f"exported {len(df)} MLflow runs")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    steps = {"schedules": schedule_study, "batch": batch_study, "plotbatch": plot_batch, "accum": accum_study,
             "resume": resume_study, "export": export_mlflow}
    for k, fn in steps.items():
        if which in (k, "all") or (which == "baseline" and k == "schedules"):
            fn()
