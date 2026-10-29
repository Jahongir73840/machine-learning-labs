"""Step 3: parameters (torchinfo), hand-calculated vs thop FLOPs, inference latency.

Conventions
- FLOPs = 2 x multiply-accumulates (MACs). thop.profile returns MACs, so its
  numbers are multiplied by 2 before comparison.
- Latency: model.eval(), torch.no_grad(), 1 warm-up (5 for batch 1), then the
  median of 100 runs for batch 1 and 20 runs for batch 128.
"""
import contextlib
import csv
import io
import json
import statistics
import time

import torch
from thop import profile
from torch import nn
from torchinfo import summary

from data import RESULTS, set_seeds
from models import build_models

SEQ, D, FF = 16, 64, 128


def hand_flops():
    """One representative layer of each type, using the Ch. 4 formulas."""
    mlp_fc1 = 2 * 784 * 256  # Linear: 2 x in x out (per sample)
    conv2 = 2 * 3 * 3 * 16 * 32 * 14 * 14  # Conv2d: 2 K K Cin Cout Hout Wout
    qkv = 2 * SEQ * D * 3 * D
    scores = 2 * SEQ**2 * D
    weighted_sum = 2 * SEQ**2 * D  # softmax(QK^T) @ V
    out_proj = 2 * SEQ * D * D
    ffn = 2 * SEQ * D * FF + 2 * SEQ * FF * D
    return {
        "MLP Linear(784,256)": {"hand": mlp_fc1},
        "CNN Conv2d(16,32,3) on 14x14": {"hand": conv2},
        "Attention encoder layer": {
            "hand": qkv + scores + weighted_sum + out_proj + ffn,
            "breakdown": {"qkv_proj": qkv, "scores_QK^T": scores, "attn_x_V": weighted_sum,
                          "out_proj": out_proj, "ffn": ffn},
        },
    }


def thop_flops(module, x):
    with contextlib.redirect_stdout(io.StringIO()):
        macs, _ = profile(module, inputs=(x,), verbose=False)
    return 2 * macs


def count_attention_flops_by_hooks(layer, x):
    """Count FLOPs of every nn.Linear inside an encoder layer with forward hooks.

    Run in train mode so PyTorch uses the Python path (in eval + no_grad it
    switches to a fused 'fast path' kernel and submodule hooks never fire).
    """
    total = {"linear": 0}

    def hook(m, inp, out):
        total["linear"] += 2 * inp[0].numel() // inp[0].shape[-1] * m.in_features * m.out_features

    handles = [m.register_forward_hook(hook) for m in layer.modules() if isinstance(m, nn.Linear)]
    layer.train()
    with torch.no_grad():
        layer(x)
    for h in handles:
        h.remove()
    # in_proj of MultiheadAttention is a raw weight (not an nn.Linear), and the
    # QK^T and attn@V matmuls are functional calls, so add those analytically.
    qkv = 2 * SEQ * D * 3 * D
    return total["linear"] + qkv, total["linear"]


def latency(model, batch, runs, warmup):
    model.eval()
    x = torch.randn(batch, 1, 28, 28)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1000


def main():
    set_seeds()
    models = build_models()
    x1 = torch.randn(1, 1, 28, 28)
    rows, info = [], {"torch_threads": torch.get_num_threads()}

    for name, model in models.items():
        stats = summary(model, input_size=(1, 1, 28, 28), verbose=0)
        (RESULTS / f"torchinfo_{name}.txt").write_text(str(stats), encoding="utf-8")
        model.eval()
        whole_thop = thop_flops(model, x1)
        rows.append({
            "model": name,
            "params_torchinfo": stats.total_params,
            "params_pytorch": sum(p.numel() for p in model.parameters()),
            "flops_thop_whole_model": whole_thop,
            "latency_b1_ms": round(latency(model, 1, 100, 5), 4),
            "latency_b128_ms": round(latency(model, 128, 20, 1), 4),
        })
        print(rows[-1])

    hand = hand_flops()
    mlp_fc1 = models["MLP"].net[1]
    conv2 = models["CNN"].net[3]
    enc_layer = models["Attention"].encoder.layers[0]
    seq_in = torch.randn(1, SEQ, D)

    hand["MLP Linear(784,256)"]["thop"] = thop_flops(mlp_fc1, torch.randn(1, 784))
    hand["CNN Conv2d(16,32,3) on 14x14"]["thop"] = thop_flops(conv2, torch.randn(1, 16, 14, 14))
    enc_layer.eval()
    hand["Attention encoder layer"]["thop"] = thop_flops(enc_layer, seq_in)
    hooks_total, hooks_linear_only = count_attention_flops_by_hooks(enc_layer, seq_in)
    hand["Attention encoder layer"]["hooks_linear_modules_only"] = hooks_linear_only
    hand["Attention encoder layer"]["hooks_plus_in_proj"] = hooks_total

    flop_rows = []
    for layer, d in hand.items():
        gap = (d["thop"] - d["hand"]) / d["hand"] * 100
        flop_rows.append({"layer": layer, "hand_flops": d["hand"], "thop_flops": d["thop"],
                          "gap_percent": round(gap, 2)})
        print(f"{layer}: hand {d['hand']:,}  thop {d['thop']:,}  gap {gap:+.1f}%")
    print("Attention hooks:", hooks_linear_only, hooks_total)

    with open(RESULTS / "cost.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(RESULTS / "flops_hand_vs_thop.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flop_rows[0]))
        writer.writeheader()
        writer.writerows(flop_rows)
    info["hand_flops_detail"] = hand
    with open(RESULTS / "flops_detail.json", "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
