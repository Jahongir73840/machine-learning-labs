"""Steps 3-5: forward-pass shape check, initial loss check, numerical gradient check."""
import json

import numpy as np

from data import RESULTS, SEED, load_data, set_seeds
from nn import (backward, cross_entropy, forward, init_params, loss_difference, loss_from_logits,
                sgd_step)

EPS = 1e-5
N_CHECKS = 10
THRESHOLD = 1e-6
CHECK_BATCH = 32


def check_forward(params, X):
    P, _ = forward(params, X)
    row_sums = P.sum(axis=1)
    return {
        "output_shape": list(P.shape),
        "shape_ok": P.shape == (X.shape[0], 10),
        "max_abs_row_sum_error": float(np.abs(row_sums - 1).max()),
        "rows_sum_to_1": bool(np.all(np.abs(row_sums - 1) < 1e-6)),
    }


def gradient_check(params, X, Y, rng, stable=True):
    """Nudge 10 random weights by +/-EPS and compare central differences with backprop.

    Weights are drawn from all three weight matrices (W1, W2, W3) so that every
    layer's gradient formula is exercised. Weights whose gradient is exactly 0
    on this batch (e.g. W1 rows of pixels that are always 0 in digits, or dead
    ReLU units) are re-drawn: 0 == 0 would be an uninformative "pass".

    stable=True computes L(+) - L(-) with nn.loss_difference; stable=False
    subtracts two separately computed losses (naive, kept for comparison).
    """
    _, cache = forward(params, X)
    grads = backward(params, cache, Y)
    weight_names = ["W1", "W2", "W3"]
    rows = []
    for i in range(N_CHECKS):
        name = weight_names[i % 3] if i < 9 else str(rng.choice(weight_names))
        while True:
            idx = tuple(int(rng.integers(0, s)) for s in params[name].shape)
            if grads[name][idx] != 0.0:
                break
        orig = params[name][idx]
        params[name][idx] = orig + EPS
        z_plus = forward(params, X)[1]["Z3"]
        params[name][idx] = orig - EPS
        z_minus = forward(params, X)[1]["Z3"]
        params[name][idx] = orig
        if stable:
            diff = loss_difference(z_plus, z_minus, Y)
        else:
            diff = loss_from_logits(z_plus, Y) - loss_from_logits(z_minus, Y)
        numeric = diff / (2 * EPS)
        analytic = grads[name][idx]
        denom = max(abs(analytic), abs(numeric), 1e-12)
        rel = abs(analytic - numeric) / denom
        rows.append({
            "param": name, "index": list(idx), "analytic": float(analytic),
            "numeric": float(numeric), "relative_error": float(rel), "pass": bool(rel < THRESHOLD),
        })
    return rows


def run_grad_check(label, params, X, Y, rng, stable=True):
    rows = gradient_check(params, X, Y, rng, stable)
    n_pass = sum(r["pass"] for r in rows)
    print(f"\nGradient check ({label}): {n_pass}/{N_CHECKS} below {THRESHOLD:g}")
    for r in rows:
        print(f"  {r['param']}{tuple(r['index'])}: analytic={r['analytic']:+.6e} "
              f"numeric={r['numeric']:+.6e} rel_err={r['relative_error']:.2e} "
              f"{'PASS' if r['pass'] else 'FAIL'}")
    return {"state": label, "n_pass": n_pass, "required": 9, "passed": n_pass >= 9, "checks": rows}


def main():
    set_seeds()
    X_train, _, _, _, Y_train, _ = load_data()
    rng = np.random.default_rng(SEED)
    report = {}

    for width in (16, 64):
        params = init_params(width, rng=np.random.default_rng(SEED))
        fwd = check_forward(params, X_train)
        P, _ = forward(params, X_train)
        loss0 = cross_entropy(P, Y_train)
        fwd["initial_loss"] = loss0
        fwd["ln10"] = float(np.log(10))
        print(f"W={width}: output {fwd['output_shape']}, rows sum to 1: {fwd['rows_sum_to_1']} "
              f"(max err {fwd['max_abs_row_sum_error']:.1e}), initial loss {loss0:.4f} vs ln(10)=2.3026")
        report[f"W{width}"] = fwd

    # Gradient check on the W=64 network, float64, a fixed batch of 32 training samples.
    Xb, Yb = X_train[:CHECK_BATCH], Y_train[:CHECK_BATCH]
    params = init_params(64, rng=np.random.default_rng(SEED))
    report["grad_check_at_init"] = run_grad_check(
        "at initialisation, stable loss difference", params, Xb, Yb, np.random.default_rng(SEED))
    # Same 10 weights, naive L(+) - L(-): shows the floating-point noise floor.
    report["grad_check_at_init_naive"] = run_grad_check(
        "at initialisation, naive L(+) - L(-)", params, Xb, Yb, np.random.default_rng(SEED), stable=False)

    # And on a partly trained network (200 SGD steps, lr=0.1), new random weights.
    for step in range(200):
        start = (step * 32) % (len(X_train) - 32)
        _, cache = forward(params, X_train[start:start + 32])
        sgd_step(params, backward(params, cache, Y_train[start:start + 32]), 0.1)
    report["grad_check_after_200_steps"] = run_grad_check(
        "after 200 SGD steps, stable loss difference", params, Xb, Yb, rng)

    with open(RESULTS / "sanity_checks.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
