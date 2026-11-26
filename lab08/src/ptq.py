"""Tasks 2, 3 and 5: post-training quantization of the Lab 7 models, combined with pruning/distillation.

Backend: fbgemm (Intel x86-64 laptop CPU).
Dynamic PTQ: torch.ao.quantization.quantize_dynamic on nn.Linear -> int8 weights,
  activations quantized on the fly per batch; convolutions stay float32
  (dynamic quantization supports only Linear/RNN layers).
Static PTQ (FX graph mode): fuse conv/linear + ReLU, insert observers, calibrate
  on 500 random training images, convert -> int8 weights AND int8 activations
  with fixed scales; every conv and linear runs as an int8 kernel.
Calibration study: the same static PTQ calibrated on data that does not represent
  deployment inputs (one class only, Gaussian noise, images without normalisation).
"""
import copy
import csv
import json

import torch
from torch import nn
from torch.ao.quantization import get_default_qconfig_mapping, quantize_dynamic
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

from qcommon import BACKEND, RESULTS, evaluate, get_data, latency_ms, load_model, set_seeds, size_bytes

CALIB_N = 500


def dynamic_quant(model):
    return quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


def static_quant(model, calib_x):
    m = copy.deepcopy(model).eval()
    prepared = prepare_fx(m, get_default_qconfig_mapping(BACKEND), example_inputs=(calib_x[:1],))
    with torch.no_grad():
        for i in range(0, len(calib_x), 100):
            prepared(calib_x[i:i + 100])
    return convert_fx(prepared)


def calibration_sets(train):
    g = torch.Generator().manual_seed(42)
    x, y = train.tensors
    idx = torch.randperm(len(y), generator=g)[:CALIB_N]
    one_class = (y == 1).nonzero().flatten()[:CALIB_N]  # class 1 = Trouser
    return {
        "500 random training images (representative)": x[idx],
        "500 images of one class (Trouser)": x[one_class],
        "500 Gaussian-noise images N(0,1)": torch.randn(CALIB_N, 1, 28, 28, generator=g),
        "500 training images without normalisation ([0,1] pixels)": x[idx] * 0.3530 + 0.2860,
    }


def measure(name, model, test, base_name, technique):
    return {"variant": name, "base_model": base_name, "technique": technique,
            "test_acc": round(evaluate(model, test), 4), "size_bytes": size_bytes(model),
            "latency_b1_ms": round(latency_ms(model, 1), 4), "latency_b64_ms": round(latency_ms(model, 64, runs=100), 3)}


def main():
    set_seeds()
    train, _, test = get_data()
    calib = calibration_sets(train)
    rep = calib["500 random training images (representative)"]

    rows = []
    fp32 = {n: load_model(n) for n in ["baseline", "pruned_global_90", "structured_50", "student_kd"]}
    rows.append(measure("baseline (fp32)", fp32["baseline"], test, "baseline", "none"))
    rows.append(measure("pruned, unstructured 90% (fp32)", fp32["pruned_global_90"], test, "pruned_global_90", "pruning"))
    rows.append(measure("pruned, structured 50% (fp32)", fp32["structured_50"], test, "structured_50", "pruning"))
    rows.append(measure("distilled student (fp32)", fp32["student_kd"], test, "student_kd", "distillation"))
    rows.append(measure("dynamic quant (int8 Linear)", dynamic_quant(fp32["baseline"]), test, "baseline", "dynamic PTQ"))
    rows.append(measure("static quant (int8)", static_quant(fp32["baseline"], rep), test, "baseline", "static PTQ"))
    rows.append(measure("pruned unstructured 90% + dynamic quant", dynamic_quant(fp32["pruned_global_90"]), test,
                        "pruned_global_90", "pruning + dynamic PTQ"))
    rows.append(measure("pruned unstructured 90% + static quant", static_quant(fp32["pruned_global_90"], rep), test,
                        "pruned_global_90", "pruning + static PTQ"))
    rows.append(measure("pruned structured 50% + static quant", static_quant(fp32["structured_50"], rep), test,
                        "structured_50", "pruning + static PTQ"))
    rows.append(measure("distilled + dynamic quant", dynamic_quant(fp32["student_kd"]), test, "student_kd",
                        "distillation + dynamic PTQ"))
    rows.append(measure("distilled + static quant", static_quant(fp32["student_kd"], rep), test, "student_kd",
                        "distillation + static PTQ"))
    base = rows[0]
    for r in rows:
        r["acc_change_pp"] = round(100 * (r["test_acc"] - base["test_acc"]), 2)
        r["size_ratio"] = round(base["size_bytes"] / r["size_bytes"], 2)
        r["speedup_b1"] = round(base["latency_b1_ms"] / r["latency_b1_ms"], 2)
        r["speedup_b64"] = round(base["latency_b64_ms"] / r["latency_b64_ms"], 2)
        print(r, flush=True)
    with open(RESULTS / "variants.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # calibration study (baseline, static PTQ)
    calib_rows = []
    for cname, cx in calib.items():
        q = static_quant(fp32["baseline"], cx)
        calib_rows.append({"calibration_data": cname, "test_acc": round(evaluate(q, test), 4),
                           "input_scale": float(q.state_dict().get("conv1_input_scale_0", torch.tensor(float("nan"))))})
        print(calib_rows[-1], flush=True)
    with open(RESULTS / "calibration_study.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(calib_rows[0]))
        w.writeheader()
        w.writerows(calib_rows)
    (RESULTS / "quant_backend.json").write_text(json.dumps({
        "engine": torch.backends.quantized.engine, "supported_engines": torch.backends.quantized.supported_engines,
        "torch_threads": torch.get_num_threads(), "calibration_images": CALIB_N}, indent=1))

    plot()


def plot():
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(RESULTS / "variants.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), sharey=True)
    cmap = plt.get_cmap("tab20")
    for ax, key, label in [(axes[0], "latency_b1_ms", "latency, batch 1 (ms, median of 200)"),
                           (axes[1], "latency_b64_ms", "latency, batch 64 (ms, median of 100)"),
                           (axes[2], "size_bytes", "size on disk (KB, state_dict)")]:
        for k, r in df.iterrows():
            x = r[key] / 1024 if key == "size_bytes" else r[key]
            marker = "o" if "quant" not in r["variant"] else ("s" if "static" in r["variant"] else "^")
            ax.scatter(x, r["test_acc"], s=80, marker=marker, color=cmap(k), edgecolor="black", lw=0.5,
                       label=f"{k + 1}. {r['variant']}")
            ax.annotate(str(k + 1), (x, r["test_acc"]), fontsize=7, textcoords="offset points", xytext=(5, 4))
        ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("test accuracy")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Fashion-MNIST compression variants (o fp32, ^ dynamic int8, s static int8; fbgemm, 14 threads)")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(RESULTS / "accuracy_vs_latency_size.png", dpi=150)


if __name__ == "__main__":
    import sys
    plot() if "--plot" in sys.argv else main()
