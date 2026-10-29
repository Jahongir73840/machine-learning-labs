"""Step 7: time forward and backward passes separately (1 warm-up, median of 100 runs).

Also counts the multiply-accumulate work of the matrix multiplications so the
timings can be related to matmul cost.
"""
import csv
import statistics
import time

import numpy as np

from data import RESULTS, SEED, load_data, set_seeds
from nn import backward, forward, init_params

N_RUNS = 100


def matmul_flops(batch, width):
    """FLOPs (2 x MACs) of the matmuls in each pass."""
    fwd = 2 * batch * (64 * width + width * width + width * 10)
    # backward: one matmul per weight gradient + one per propagated activation gradient
    # (dA2 = dZ3 W3^T, dA1 = dZ2 W2^T; no gradient w.r.t. the input X is needed).
    bwd = 2 * batch * (64 * width + width * width + width * 10) + 2 * batch * (10 * width + width * width)
    return fwd, bwd


def median_time(fn):
    fn()  # warm-up
    times = []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main():
    set_seeds()
    X_train, _, _, _, Y_train, _ = load_data()
    rows = []
    for width in (16, 64):
        params = init_params(width, rng=np.random.default_rng(SEED))
        for batch in (32, len(X_train)):
            X, Y = X_train[:batch], Y_train[:batch]
            _, cache = forward(params, X)
            t_fwd = median_time(lambda: forward(params, X))
            t_bwd = median_time(lambda: backward(params, cache, Y))
            f_fwd, f_bwd = matmul_flops(batch, width)
            rows.append({
                "width": width, "batch": batch,
                "forward_median_us": round(t_fwd * 1e6, 2),
                "backward_median_us": round(t_bwd * 1e6, 2),
                "backward_over_forward": round(t_bwd / t_fwd, 2),
                "forward_matmul_flops": f_fwd, "backward_matmul_flops": f_bwd,
                "flops_ratio_bwd_fwd": round(f_bwd / f_fwd, 2),
            })
            print(rows[-1])
    with open(RESULTS / "timing.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
