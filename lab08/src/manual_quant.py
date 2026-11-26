"""Task 1: quantize one weight tensor by hand.

Tensor: fc1.weight of the Lab 7 baseline (300 x 3136 = 940,800 weights, 98% of the model).
Also conv2.weight (64 x 32 x 3 x 3) for comparison.
Symmetric quantization, zero-point 0, b bits:
    qmax  = 2^(b-1) - 1            (127 for int8, 7 for int4, 1 for int2)
    scale = max(|W|) / qmax        per tensor, or per output channel (row)
    q     = clamp(round(W / scale), -qmax, qmax)   -> integers
    W_hat = q * scale              (dequantized)
    MSE   = mean((W - W_hat)^2)
The int8 per-tensor result is cross-checked against torch.quantize_per_tensor.
"""
import csv
import json

import torch

from qcommon import RESULTS, load_model


def quantize(w, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        maxabs = w.abs().reshape(w.shape[0], -1).max(dim=1).values
        scale = (maxabs / qmax).reshape(-1, *([1] * (w.dim() - 1)))
    else:
        scale = w.abs().max() / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return q, scale, q * scale


def main():
    model = load_model("baseline")
    rows, checks = [], {}
    for tname in ("fc1.weight", "conv2.weight"):
        w = dict(model.named_parameters())[tname].detach()
        var = w.var().item()
        for bits in (8, 4, 2):
            for per_channel in (False, True):
                q, scale, w_hat = quantize(w, bits, per_channel)
                err = w - w_hat
                mse = err.pow(2).mean().item()
                rows.append({
                    "tensor": tname, "shape": "x".join(map(str, w.shape)), "bits": bits,
                    "granularity": "per-channel" if per_channel else "per-tensor",
                    "levels_used": int(torch.unique(q).numel()), "levels_available": 2 * (2 ** (bits - 1) - 1) + 1,
                    "scale": f"{scale.item():.3e}" if not per_channel else
                             f"{scale.min().item():.3e}..{scale.max().item():.3e}",
                    "mse": mse, "relative_mse": mse / var, "sqnr_db": round(10 * torch.log10(torch.tensor(var / mse)).item(), 2),
                    "max_abs_error": err.abs().max().item(),
                    "fraction_rounded_to_zero": round((q == 0).float().mean().item(), 4),
                })
                print({k: rows[-1][k] for k in ("tensor", "bits", "granularity", "mse", "sqnr_db",
                                                 "fraction_rounded_to_zero")})
        # cross-check int8 per tensor against PyTorch's own quantizer
        _, scale, w_hat = quantize(w, 8, False)
        tq = torch.quantize_per_tensor(w, scale.item(), 0, torch.qint8)
        checks[tname] = {"max_abs_diff_vs_torch_quantize_per_tensor": (tq.dequantize() - w_hat).abs().max().item()}
    with open(RESULTS / "manual_quant.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (RESULTS / "manual_quant_checks.json").write_text(json.dumps(checks, indent=1))
    print(checks)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w = model.fc1.weight.detach()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(w.flatten().numpy(), bins=200, color="gray")
    axes[0].set_yscale("log")
    for bits, c in [(4, "C1"), (2, "C3")]:
        _, scale, _ = quantize(w, bits, False)
        qmax = 2 ** (bits - 1) - 1
        for k in range(-qmax, qmax + 1):
            axes[0].axvline(k * scale.item(), color=c, lw=0.8, alpha=0.8)
    axes[0].set_title("fc1.weight histogram (log) with int4 (orange) / int2 (red) levels, per-tensor")
    axes[0].set_xlabel("weight value")
    for gran, st in [("per-tensor", "o-"), ("per-channel", "s--")]:
        rs = [r for r in rows if r["tensor"] == "fc1.weight" and r["granularity"] == gran]
        axes[1].plot([r["bits"] for r in rs], [r["mse"] for r in rs], st, label=gran)
    axes[1].set_yscale("log")
    axes[1].set_xticks([2, 4, 8])
    axes[1].set_xlabel("bits")
    axes[1].set_ylabel("MSE (W vs dequantized W)")
    axes[1].set_title("fc1.weight reconstruction error")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "manual_quant.png", dpi=150)


if __name__ == "__main__":
    main()
