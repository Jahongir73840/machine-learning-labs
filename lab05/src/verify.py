"""Task 4: check the engine against PyTorch autograd and central differences.

Expression: ((a*b + c)**2).relu().sum() on vectors a, b, c of length 8.
Also: a gradient-accumulation test where one leaf is used several times, and the
same test with a deliberately broken engine that OVERWRITES gradients.
"""
import json
import random

import torch

from common import RESULTS, set_seeds
from engine import Value, vsum

N = 8
H = 1e-6  # finite-difference step


def f_float(a, b, c):
    return sum(max((ai * bi + ci) ** 2, 0.0) for ai, bi, ci in zip(a, b, c))


def engine_grads(a, b, c):
    A, B, C = ([Value(x) for x in v] for v in (a, b, c))
    out = vsum([((ai * bi + ci) ** 2).relu() for ai, bi, ci in zip(A, B, C)])
    order = out.backward()
    ops = {}
    for node in order:
        ops[node._op or "leaf"] = ops.get(node._op or "leaf", 0) + 1
    return out.data, [[v.grad for v in V] for V in (A, B, C)], len(order), ops


def torch_grads(a, b, c):
    A, B, C = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (a, b, c))
    out = ((A * B + C) ** 2).relu().sum()
    out.backward()
    return out.item(), [t.grad.tolist() for t in (A, B, C)]


def numeric_grads(a, b, c):
    vecs = [list(a), list(b), list(c)]
    grads = []
    for v in vecs:
        g = []
        for i in range(N):
            old = v[i]
            v[i] = old + H
            fp = f_float(*vecs)
            v[i] = old - H
            fm = f_float(*vecs)
            v[i] = old
            g.append((fp - fm) / (2 * H))
        grads.append(g)
    return grads


def max_abs_diff(g1, g2):
    return max(abs(x - y) for v1, v2 in zip(g1, g2) for x, y in zip(v1, v2))


def accumulation_test():
    """y = x*x*x + x*x + x  -> dy/dx = 3x^2 + 2x + 1. x appears 6 times in the graph."""
    x = Value(1.5)
    y = x * x * x + x * x + x
    y.backward()
    analytic = 3 * 1.5 ** 2 + 2 * 1.5 + 1

    # Broken variant: same graph, but every local rule ASSIGNS instead of adding.
    x2 = Value(1.5)
    y2 = x2 * x2 * x2 + x2 * x2 + x2
    order = y2.topological_order()
    for n in order:
        n.grad = 0.0
    y2.grad = 1.0
    for node in reversed(order):
        if node._op == "+":
            p, q = node._parents
            p.grad, q.grad = node.grad, node.grad
        elif node._op == "*":
            p, q = node._parents
            gp, gq = q.data * node.grad, p.data * node.grad
            p.grad = gp
            q.grad = gq
    return {"x": 1.5, "expected_3x2_2x_1": analytic, "engine_accumulate": x.grad,
            "broken_engine_overwrite": x2.grad}


def main():
    set_seeds()
    rng = random.Random(42)
    a, b, c = ([rng.uniform(-2, 2) for _ in range(N)] for _ in range(3))

    val_e, g_e, n_nodes, ops = engine_grads(a, b, c)
    val_t, g_t = torch_grads(a, b, c)
    g_n = numeric_grads(a, b, c)

    result = {
        "expression": "((a*b + c)**2).relu().sum()",
        "n": N,
        "inputs": {"a": a, "b": b, "c": c},
        "value_engine": val_e,
        "value_torch": val_t,
        "graph_nodes": n_nodes,
        "graph_ops": ops,
        "max_abs_diff_engine_vs_torch": max_abs_diff(g_e, g_t),
        "max_abs_diff_engine_vs_numeric": max_abs_diff(g_e, g_n),
        "max_abs_diff_torch_vs_numeric": max_abs_diff(g_t, g_n),
        "threshold": 1e-6,
        "grads": {"engine": dict(zip("abc", g_e)), "torch": dict(zip("abc", g_t)),
                  "numeric": dict(zip("abc", g_n))},
        "accumulation_test": accumulation_test(),
    }
    result["pass"] = (result["max_abs_diff_engine_vs_torch"] < 1e-6
                      and result["max_abs_diff_engine_vs_numeric"] < 1e-6)
    with open(RESULTS / "gradient_check.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"value engine={val_e:.12f} torch={val_t:.12f}; graph {n_nodes} nodes {ops}")
    print(f"max|engine-torch|={result['max_abs_diff_engine_vs_torch']:.3e}  "
          f"max|engine-numeric|={result['max_abs_diff_engine_vs_numeric']:.3e}  pass={result['pass']}")
    print("accumulation:", result["accumulation_test"])


if __name__ == "__main__":
    main()
