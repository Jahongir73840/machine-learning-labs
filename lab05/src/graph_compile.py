"""Task 6: inspect PyTorch graphs, eager vs compiled/traced execution, tensor layout.

(a) Graph of a small model: the autograd graph (grad_fn chain) built by eager
    execution, and the static graph captured by torch.fx and torch.jit.trace.
(b) Eager vs torch.compile vs torch.jit.trace vs torch.jit.script after warm-up,
    on the Lab 3 MLP (784-256-128-10) at batch 1 and 128. Median of 200 runs.
(c) Tensor shape / dtype / stride / contiguity, and how a non-contiguous view
    (transpose) changes the speed of the same operation.
"""
import csv
import json
import statistics
import time

import torch
import torch._dynamo
import torch.fx
from torch import nn

from common import RESULTS, set_seeds

RUNS = 200


class SmallMLP(nn.Module):
    """The Lab 3 MLP: 784 -> 256 -> ReLU -> 128 -> ReLU -> 10."""

    def __init__(self):
        super().__init__()
        self.fc1, self.fc2, self.fc3 = nn.Linear(784, 256), nn.Linear(256, 128), nn.Linear(128, 10)

    def forward(self, x):
        x = x.flatten(1)
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))


def median_ms(fn, x, runs=RUNS, warmup=20):
    with torch.no_grad():
        for _ in range(warmup):
            fn(x)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn(x)
            times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1000


def autograd_graph(out):
    """Walk grad_fn -> next_functions from the output back to the leaves."""
    lines, seen, stack = [], set(), [(out.grad_fn, 0)]
    while stack:
        fn, depth = stack.pop()
        if fn is None or fn in seen:
            continue
        seen.add(fn)
        name = type(fn).__name__
        if name == "AccumulateGrad":
            name += f"  (leaf {tuple(fn.variable.shape)})"
        lines.append("  " * depth + name)
        for nxt, _ in fn.next_functions:
            stack.append((nxt, depth + 1))
    return lines


def inspect_graphs(model, x):
    out = model(x)
    text = ["# 1. Autograd graph built during the eager forward pass (output -> leaves)", ""]
    text += autograd_graph(out.sum())
    text += ["", "# 2. torch.fx symbolic trace (static graph of the forward pass)", ""]
    gm = torch.fx.symbolic_trace(model)
    text += [f"{n.op:14s} {n.name:10s} target={n.target}" for n in gm.graph.nodes]
    text += ["", "# 3. torch.jit.trace graph (TorchScript IR, inlined)", ""]
    traced = torch.jit.trace(model, x)
    # drop the trailing '# <source file>:<line>' comments (local absolute paths)
    text += [line.split(" # ")[0] for line in str(traced.inlined_graph).splitlines()]
    (RESULTS / "graph_inspection.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    return len(list(gm.graph.nodes))


def tensor_layout():
    """Shape/dtype/stride/contiguity and the cost of a non-contiguous view."""
    set_seeds()
    a = torch.randn(4096, 4096)
    t = a.t()  # a view: same storage, swapped strides
    info = {}
    for name, ten in [("a", a), ("a.t() (view)", t), ("a.t().contiguous()", t.contiguous()),
                      ("a[:, ::2] (strided slice)", a[:, ::2])]:
        info[name] = {"shape": list(ten.shape), "dtype": str(ten.dtype), "stride": list(ten.stride()),
                      "is_contiguous": ten.is_contiguous(),
                      "shares_storage_with_a": ten.untyped_storage().data_ptr() == a.untyped_storage().data_ptr()}
    try:
        t.view(-1)
        info["t.view(-1)"] = "ok"
    except RuntimeError as e:
        info["t.view(-1)"] = "RuntimeError: " + str(e).split(".")[0]

    s = a[:, ::2]  # strided slice: non-contiguous AND not dense (gaps in memory)
    cases = [  # (operation, view kind, fn, non-contiguous view)
        ("elementwise x*2+1", "transpose a.t()", lambda x: x * 2 + 1, t),
        ("row sum x.sum(dim=1)", "transpose a.t()", lambda x: x.sum(dim=1), t),
        ("matmul x @ x (4096x4096)", "transpose a.t()", lambda x: x @ x, t),
        ("elementwise x*2+1", "strided slice a[:, ::2]", lambda x: x * 2 + 1, s),
        ("row sum x.sum(dim=1)", "strided slice a[:, ::2]", lambda x: x.sum(dim=1), s),
    ]
    rows = []
    for op, kind, fn, view in cases:
        dense = view.contiguous()
        runs = 5 if "matmul" in op else 30
        c = median_ms(fn, dense, runs=runs, warmup=2)
        nc = median_ms(fn, view, runs=runs, warmup=2)
        rows.append({"operation": op, "view": kind, "contiguous_copy_ms": round(c, 3),
                     "non_contiguous_view_ms": round(nc, 3), "slowdown_x": round(nc / c, 2)})
        print(rows[-1])
    for kind, view in [("transpose a.t()", t), ("strided slice a[:, ::2]", s)]:
        ms = median_ms(lambda x: x.contiguous(), view, runs=30, warmup=2)
        rows.append({"operation": "making it contiguous: x.contiguous()", "view": kind,
                     "contiguous_copy_ms": "", "non_contiguous_view_ms": round(ms, 3), "slowdown_x": ""})
        print(rows[-1])
    return info, rows


def main():
    set_seeds()
    torch.set_num_threads(torch.get_num_threads())
    model = SmallMLP().eval()
    n_fx = inspect_graphs(model, torch.randn(1, 1, 28, 28))

    variants = {"eager": model}
    notes = {}
    t0 = time.perf_counter()
    variants["torch.jit.trace"] = torch.jit.freeze(torch.jit.trace(model, torch.randn(1, 1, 28, 28)))
    notes["jit.trace build_s"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter()
    variants["torch.jit.script"] = torch.jit.freeze(torch.jit.script(model))
    notes["jit.script build_s"] = round(time.perf_counter() - t0, 3)
    torch._dynamo.reset()
    try:
        compiled = torch.compile(model)
        with torch.no_grad():
            t0 = time.perf_counter()
            compiled(torch.randn(1, 1, 28, 28))
            notes["torch.compile first call (b=1) s"] = round(time.perf_counter() - t0, 3)
            t0 = time.perf_counter()
            compiled(torch.randn(128, 1, 28, 28))
            notes["torch.compile first call (b=128, recompile) s"] = round(time.perf_counter() - t0, 3)
        variants["torch.compile (inductor)"] = compiled
        notes["torch.compile"] = "supported"
    except Exception as e:  # pragma: no cover - platform dependent
        notes["torch.compile"] = f"unsupported: {type(e).__name__}: {str(e)[:200]}"
        # Graph capture still works without a C++ compiler: TorchDynamo + AOTAutograd
        # with an eager backend (no code generation, so no kernel fusion).
        torch._dynamo.reset()
        aot = torch.compile(model, backend="aot_eager")
        with torch.no_grad():
            t0 = time.perf_counter()
            aot(torch.randn(1, 1, 28, 28))
            notes["torch.compile(aot_eager) first call s"] = round(time.perf_counter() - t0, 3)
        variants["torch.compile(backend='aot_eager')"] = aot
    print(notes)

    rows = []
    for batch in (1, 128):
        x = torch.randn(batch, 1, 28, 28)
        ref = model(x)
        eager_ms = None
        for name, fn in variants.items():
            with torch.no_grad():
                diff = (fn(x) - ref).abs().max().item()
            ms = median_ms(fn, x)
            eager_ms = ms if name == "eager" else eager_ms
            rows.append({"variant": name, "batch": batch, "median_ms": round(ms, 4),
                         "speedup_vs_eager": round(eager_ms / ms, 2), "max_abs_diff_vs_eager": diff})
            print(rows[-1])
    with open(RESULTS / "eager_vs_compiled.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    layout, layout_rows = tensor_layout()
    with open(RESULTS / "contiguity_timing.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(layout_rows[0]))
        w.writeheader()
        w.writerows(layout_rows)
    with open(RESULTS / "graph_and_layout.json", "w") as f:
        json.dump({"fx_graph_nodes": n_fx, "compile_notes": notes, "torch_threads": torch.get_num_threads(),
                   "tensor_layout": layout}, f, indent=2)


if __name__ == "__main__":
    main()
