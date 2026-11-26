"""Task 4 (memory part): training memory per batch size, measured in a clean process.

Inside a training run the RSS hardly moves: normalising the dataset frees
~hundreds of MB that the allocator keeps, and the activations of later steps
fit into that already-committed memory. So memory is measured here in a fresh
process per batch size that never loads the dataset: model + Adam + a random
batch, 5 training steps, RSS sampled every 1 ms; reported = peak RSS minus
RSS before the first step. Also reported: the analytical size of the forward
activations kept for backward (float32).

    python lab06/src/mem_probe.py            (runs all batch sizes, each in a subprocess)
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
BATCHES = [32, 64, 128, 256, 512]


def activation_bytes(b):
    # conv1 out, relu out, pool out, conv2 out, relu out, pool out, flatten/linear in, logits (float32)
    elems = b * (16 * 28 * 28 * 2 + 16 * 14 * 14 + 32 * 14 * 14 * 2 + 32 * 7 * 7 + 10)
    return 4 * elems


def probe(b):
    import gc

    import torch
    from torch import nn

    sys.path.insert(0, str(SRC))
    from model import build_model
    from train import RSSSampler

    torch.manual_seed(0)
    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x, y = torch.randn(b, 1, 28, 28), torch.randint(0, 10, (b,))
    gc.collect()
    s = RSSSampler(interval=0.001)
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    peak = s.stop()
    return {"batch_size": b, "rss_before_mb": round(s.start_mb, 1), "peak_rss_mb": round(peak, 1),
            "training_memory_mb": round(peak - s.start_mb, 1),
            "activations_analytic_mb": round(activation_bytes(b) / 2**20, 1)}


def main():
    rows = []
    for b in BATCHES:
        out = subprocess.run([sys.executable, __file__, str(b)], capture_output=True, text=True, check=True)
        rows.append(json.loads(out.stdout.strip().splitlines()[-1]))
        print(rows[-1])
    with open(SRC.parent / "results" / "batch_memory_probe.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(probe(int(sys.argv[1]))))
    else:
        main()
