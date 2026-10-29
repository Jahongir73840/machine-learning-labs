"""Steps 3-4: measure system cost of both models and check deployment budgets.

Protocol
- Training time: 1 warm-up fit, then median of 5 timed fits.
- Single-sample inference: 1 warm-up call, then median of 100 predict() calls
  on one test row.
- Model size: joblib.dump to results/model_<name>.joblib, size on disk.
- Peak memory: memory_profiler.memory_usage samples the process RSS every 1 ms
  while the function runs. We report absolute peak RSS (what the device must
  hold, including the Python runtime) and the increase over the RSS measured
  just before the call (memory attributable to the operation itself).
"""
import csv
import os
import statistics
import time

import joblib
import psutil
from memory_profiler import memory_usage

from common import RESULTS, load_split, make_models, set_seeds

N_TRAIN_RUNS = 5
N_INFER_RUNS = 100

# Exact budgets from the lab manual. Memory is a range of device RAM in MB;
# a model fits if its peak RSS is <= the upper bound (Cloud has none).
BUDGETS = {
    "Cloud": {"mem_max_mb": None, "mem_desc": ">= 1 GB", "latency_ms": 100, "size_bytes": 500 * 1024**2},
    "Edge": {"mem_max_mb": 1024, "mem_desc": "256-1024 MB", "latency_ms": 50, "size_bytes": 50 * 1024**2},
    "Mobile": {"mem_max_mb": 256, "mem_desc": "64-256 MB", "latency_ms": 20, "size_bytes": 10 * 1024**2},
    "TinyML": {"mem_max_mb": 0.25, "mem_desc": "<= 256 KB", "latency_ms": 10, "size_bytes": 100 * 1024},
}


def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / 1024**2


def peak_memory(func):
    """Return (peak RSS MB, increase over baseline RSS MB) while func runs."""
    base = rss_mb()
    peak = max(memory_usage((func, (), {}), interval=0.001, max_usage=False, include_children=False))
    return peak, max(peak - base, 0.0)


def time_training(factory, X, y):
    factory().fit(X, y)  # warm-up
    times = []
    for _ in range(N_TRAIN_RUNS):
        model = factory()
        t0 = time.perf_counter()
        model.fit(X, y)
        times.append(time.perf_counter() - t0)
    return statistics.median(times), times


def time_inference(model, x_one):
    model.predict(x_one)  # warm-up
    times = []
    for _ in range(N_INFER_RUNS):
        t0 = time.perf_counter()
        model.predict(x_one)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def fits(budget, peak_mb, latency_ms, size_bytes):
    reasons = []
    if budget["mem_max_mb"] is not None and peak_mb > budget["mem_max_mb"]:
        reasons.append(f"memory {peak_mb:.1f} MB > {budget['mem_desc']}")
    if latency_ms > budget["latency_ms"]:
        reasons.append(f"latency {latency_ms:.3f} ms > {budget['latency_ms']} ms")
    if size_bytes > budget["size_bytes"]:
        reasons.append(f"size {size_bytes / 1024:.1f} KB > {budget['size_bytes'] / 1024:.0f} KB")
    return ("yes" if not reasons else "no"), "; ".join(reasons) or "all budgets met"


def main():
    set_seeds()
    X_train, X_test, y_train, y_test = load_split()
    x_one = X_test[:1]
    rows, fit_rows = [], []
    for name, factory in make_models().items():
        train_median, train_runs = time_training(factory, X_train, y_train)
        model = factory().fit(X_train, y_train)
        infer_median = time_inference(model, x_one)

        path = RESULTS / f"model_{name}.joblib"
        joblib.dump(model, path)
        size = path.stat().st_size

        train_peak, train_inc = peak_memory(lambda: factory().fit(X_train, y_train))
        infer_peak, infer_inc = peak_memory(lambda: [model.predict(x_one) for _ in range(N_INFER_RUNS)])

        row = {
            "model": name,
            "train_time_median_s": round(train_median, 4),
            "train_time_runs_s": " ".join(f"{t:.4f}" for t in train_runs),
            "infer_latency_median_ms": round(infer_median * 1000, 4),
            "model_size_bytes": size,
            "model_size_kb": round(size / 1024, 2),
            "train_peak_rss_mb": round(train_peak, 1),
            "train_mem_increase_mb": round(train_inc, 2),
            "infer_peak_rss_mb": round(infer_peak, 1),
            "infer_mem_increase_mb": round(infer_inc, 2),
        }
        rows.append(row)
        print(row)

        for target, budget in BUDGETS.items():
            ok, why = fits(budget, infer_peak, infer_median * 1000, size)
            # Second view: only the model's own footprint (size on disk + inference
            # increase), i.e. assuming a lean runtime instead of full CPython+sklearn.
            lean_mb = size / 1024**2 + infer_inc
            ok_lean, why_lean = fits(budget, lean_mb, infer_median * 1000, size)
            fit_rows.append({
                "model": name, "target": target,
                "memory_budget": budget["mem_desc"],
                "latency_budget_ms": budget["latency_ms"],
                "size_budget_kb": round(budget["size_bytes"] / 1024),
                "fits_python_process": ok, "reason_python_process": why,
                "fits_model_only": ok_lean, "reason_model_only": why_lean,
            })

    with open(RESULTS / "system_cost.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(RESULTS / "deployment_fit.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fit_rows[0]))
        writer.writeheader()
        writer.writerows(fit_rows)
    for r in fit_rows:
        print(f"{r['model']:>14} {r['target']:>7}: process={r['fits_python_process']:<3} "
              f"model-only={r['fits_model_only']:<3} {r['reason_python_process']}")


if __name__ == "__main__":
    main()
