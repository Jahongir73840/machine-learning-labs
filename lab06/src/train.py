"""YAML-driven, reproducible training script with checkpoints and MLflow logging.

    python lab06/src/train.py --config lab06/src/config.yaml [--set key.sub=value ...]

- Everything that defines a run lives in ONE config object (the YAML file plus
  --set overrides); it is logged to MLflow as params and as an artifact.
- Seed: Python, NumPy, torch, and a dedicated generator for shuffling.
- Checkpoint after every epoch: model, optimizer, scheduler, history, MLflow run
  id and all RNG states, so a resumed run continues exactly where it stopped.
- Gradient accumulation: the loss of each micro-batch is scaled so that one
  optimizer step sees the mean over the whole accumulated group.
"""
import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import REPO, get_datasets, make_loader, set_seeds  # noqa: E402
from model import build_model  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"


# ------------------------------------------------------------------------- config
def load_config(path=DEFAULT_CONFIG, overrides=None):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = yaml.safe_load(value)
    return cfg


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


# ----------------------------------------------------------------------- builders
def build_optimizer(cfg, params):
    o = cfg["optim"]
    if o["name"] == "adam":
        return torch.optim.Adam(params, lr=o["lr"], weight_decay=o["weight_decay"])
    if o["name"] == "sgd":
        return torch.optim.SGD(params, lr=o["lr"], momentum=o["momentum"], weight_decay=o["weight_decay"])
    raise ValueError(o["name"])


def build_scheduler(cfg, opt):
    s = cfg["scheduler"]
    if s["name"] == "none":
        return None
    if s["name"] == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=s["step_size"], gamma=s["gamma"])
    if s["name"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s["t_max"] or cfg["train"]["epochs"])
    if s["name"] == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=s["factor"],
                                                          patience=s["patience"])
    raise ValueError(s["name"])


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    loss = correct = n = 0
    for x, y in loader:
        out = model(x)
        loss += loss_fn(out, y).item()
        correct += (out.argmax(1) == y).sum().item()
        n += y.numel()
    return loss / n, correct / n


def peak_memory_mb():
    """Peak working set of this process (Windows); RSS elsewhere. Includes dataset loading."""
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 2**20


class RSSSampler:
    """Samples the process RSS every 2 ms in a background thread while training runs,
    so the peak reflects training (activations, gradients, optimizer state), not data loading."""

    def __init__(self, interval=0.002):
        import threading
        self.interval, self.proc = interval, psutil.Process()
        self.start_mb = self.proc.memory_info().rss / 2**20
        self.peak_mb = self.start_mb
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        while not self._stop.is_set():
            self.peak_mb = max(self.peak_mb, self.proc.memory_info().rss / 2**20)
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        self._t.join()
        return self.peak_mb


# -------------------------------------------------------------------- checkpoints
def ckpt_dir(cfg):
    d = REPO / cfg["checkpoint"]["dir"] / cfg["run_name"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_checkpoint(cfg, epoch, model, opt, sched, history, gen, run_id):
    state = {
        "epoch": epoch, "config": cfg, "model": model.state_dict(), "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict() if sched else None, "history": history, "mlflow_run_id": run_id,
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(), "loader": gen.get_state()},
    }
    d = ckpt_dir(cfg)
    tmp = d / "last.pt.tmp"
    torch.save(state, tmp)
    os.replace(tmp, d / "last.pt")  # atomic: an interruption never leaves a half-written checkpoint
    if cfg["checkpoint"]["keep_every_epoch"]:
        torch.save(state, d / f"epoch_{epoch}.pt")


def load_checkpoint(cfg, model, opt, sched, gen):
    state = torch.load(ckpt_dir(cfg) / "last.pt", weights_only=False)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    if sched and state["scheduler"]:
        sched.load_state_dict(state["scheduler"])
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch"])
    gen.set_state(state["rng"]["loader"])
    return state["epoch"], state["history"], state["mlflow_run_id"]


# ---------------------------------------------------------------------- training
def train_one_epoch(model, loader, opt, loss_fn, accum, n_samples, batch_size):
    model.train()
    group = accum * batch_size
    seen, running, n_steps = 0, 0.0, 0
    opt.zero_grad(set_to_none=True)
    for i, (x, y) in enumerate(loader):
        # size of the accumulation group this micro-batch belongs to (last one may be short)
        group_start = (i // accum) * group
        group_size = min(group, n_samples - group_start)
        loss_sum = loss_fn(model(x), y)  # reduction='sum'
        (loss_sum / group_size).backward()
        running += loss_sum.item()
        seen += y.numel()
        if (i + 1) % accum == 0 or seen == n_samples:
            opt.step()
            opt.zero_grad(set_to_none=True)
            n_steps += 1
    return running / seen, n_steps


def train(cfg):
    cfg = copy.deepcopy(cfg)
    set_seeds(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    d = cfg["data"]
    train_ds, val_ds, test_ds = get_datasets(d["mode"], cfg["seed"])
    train_dl = make_loader(train_ds, d["batch_size"], True, d["num_workers"], gen)
    val_dl = make_loader(val_ds, 512, False)
    test_dl = make_loader(test_ds, 512, False)

    model = build_model(cfg["model"]["name"])
    opt = build_optimizer(cfg, model.parameters())
    sched = build_scheduler(cfg, opt)
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    accum = cfg["train"]["grad_accum_steps"]

    start_epoch, history, run_id = 0, [], None
    if cfg["train"]["resume"]:
        start_epoch, history, run_id = load_checkpoint(cfg, model, opt, sched, gen)
        print(f"[resume] {cfg['run_name']}: continuing after epoch {start_epoch}")

    mlf = None
    if cfg["mlflow"]["enabled"]:
        import mlflow
        mlf = mlflow
        mlflow.set_tracking_uri((REPO / cfg["mlflow"]["tracking_uri"]).resolve().as_uri())
        mlflow.set_experiment(cfg["experiment"])
        mlflow.start_run(run_id=run_id, run_name=None if run_id else cfg["run_name"])
        run_id = mlflow.active_run().info.run_id
        if start_epoch == 0:
            mlflow.log_params(flatten(cfg))
            mlflow.log_dict(cfg, "config.yaml")
        else:
            mlflow.set_tag("resumed_after_epoch", start_epoch)

    mem_before = peak_memory_mb()
    sampler = RSSSampler()
    try:
        for epoch in range(start_epoch + 1, cfg["train"]["epochs"] + 1):
            t0 = time.perf_counter()
            train_loss, steps = train_one_epoch(model, train_dl, opt, loss_fn, accum, len(train_ds), d["batch_size"])
            train_s = time.perf_counter() - t0
            val_loss, val_acc = evaluate(model, val_dl)
            lr = opt.param_groups[0]["lr"]
            if sched is not None:
                sched.step(val_loss) if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau) else sched.step()
            row = {"epoch": epoch, "lr": lr, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc,
                   "train_s": train_s, "throughput": len(train_ds) / train_s, "optimizer_steps": steps}
            history.append(row)
            print(f"[{cfg['run_name']}] epoch {epoch}: lr={lr:.2e} train_loss={train_loss:.4f} "
                  f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} {train_s:.1f}s", flush=True)
            if mlf:
                mlf.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            save_checkpoint(cfg, epoch, model, opt, sched, history, gen, run_id)
            if cfg["train"]["stop_after_epoch"] == epoch:
                print(f"[{cfg['run_name']}] simulated interruption after epoch {epoch}")
                if mlf:
                    mlf.end_run(status="KILLED")
                return {"interrupted_after": epoch, "history": history}

        peak_train = sampler.stop()
        test_loss, test_acc = evaluate(model, test_dl)
        summary = {
            "rss_before_train_mb": sampler.start_mb, "peak_rss_during_train_mb": peak_train,
            "train_memory_increase_mb": peak_train - sampler.start_mb,
            "run_name": cfg["run_name"], "mlflow_run_id": run_id, "epochs": cfg["train"]["epochs"],
            "final_val_acc": history[-1]["val_acc"], "test_acc": test_acc, "test_loss": test_loss,
            "mean_throughput": float(np.mean([h["throughput"] for h in history[-max(1, len(history) - 1):]])),
            "peak_memory_mb": peak_memory_mb(), "memory_before_train_mb": mem_before,
            "history": history,
        }
        if mlf:
            mlf.log_metrics({"test_acc": test_acc, "test_loss": test_loss,
                             "peak_memory_mb": summary["peak_memory_mb"]})
            hist_path = ckpt_dir(cfg) / "history.json"
            hist_path.write_text(json.dumps(history, indent=1))
            mlf.log_artifact(str(hist_path))
            mlf.log_artifact(str(ckpt_dir(cfg) / "last.pt"), artifact_path="checkpoint")
            mlf.end_run()
        return summary
    except BaseException:
        if mlf and mlf.active_run():
            mlf.end_run(status="FAILED")
        raise


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. optim.lr=0.01 data.batch_size=64")
    ap.add_argument("--summary-json", default=None, help="write the run summary here")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    summary = train(cfg)
    if args.summary_json:
        Path(args.summary_json).write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main()
