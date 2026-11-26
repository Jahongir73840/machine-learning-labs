"""Lab 8 helpers. The models come from Lab 7 (lab07/results/models/*.pt); the
data, model classes, evaluation and timing helpers are imported from lab07/src/common.py."""
import io
import statistics
import sys
import time
from pathlib import Path

import torch

LAB_DIR = Path(__file__).resolve().parents[1]
REPO = LAB_DIR.parent
RESULTS = LAB_DIR / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "lab07" / "src"))
import common as lab7  # noqa: E402

BACKEND = "fbgemm"  # Intel x86-64 CPU (qnnpack would be for ARM / Apple Silicon)
torch.backends.quantized.engine = BACKEND

get_data = lab7.get_data
evaluate = lab7.evaluate
load_model = lab7.load_model
set_seeds = lab7.set_seeds


def size_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell()


def latency_ms(fn, batch, runs=200, warmup=20):
    x = torch.randn(batch, 1, 28, 28)
    with torch.no_grad():
        for _ in range(warmup):
            fn(x)
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn(x)
            ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1000
