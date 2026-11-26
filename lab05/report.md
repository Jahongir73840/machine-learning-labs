# Lab 5: Frameworks and automatic differentiation

Reading: Reddi Ch. 7 §7.3, §7.4, §7.6, §§7.7–7.8.

## 1. Goal

Build a scalar reverse-mode automatic-differentiation engine, check it against
PyTorch autograd and finite differences, train a tiny network with it and
compare its speed with PyTorch, then look at how PyTorch itself represents and
executes graphs: autograd graph, traced/compiled graphs, tensor layout.

## 2. Method

- **Engine** (`src/engine.py`). A `Value` stores `data`, `grad`, `_parents`
  (graph edges), `_op` (label) and `_backward` — a closure with the local
  derivative rule. Every operation returns a new `Value` that points to its
  inputs, so the forward pass *builds the graph* (define-by-run, like PyTorch
  eager mode).
  Primitives: `+`, `*`, `**k` (constant k), `relu`; extra `exp`, `log`,
  `sigmoid` needed for the BCE model. `-`, `/` are composed from primitives.

  | op | local rule added to the parent's grad |
  |---|---|
  | a + b | a.grad += g, b.grad += g |
  | a · b | a.grad += b·g, b.grad += a·g |
  | aᵏ | a.grad += k·aᵏ⁻¹·g |
  | relu(a) | a.grad += 1[a > 0]·g |

  `backward()`: iterative DFS gives a topological order (parents before
  children), set `out.grad = 1`, call `_backward` in reverse order. All rules
  use `+=`, so a node used in several places accumulates every path.
- **Verification** (`src/verify.py`). `((a*b + c)**2).relu().sum()` with a, b,
  c vectors of 8 random values in [−2, 2] (seed 42). Same gradients from the
  engine, from PyTorch autograd (float64) and from central differences (h = 1e−6).
  Accumulation test: y = x³ + x² + x via `x*x*x + x*x + x` (x occurs 6 times),
  also with a deliberately broken backward that assigns instead of adding.
- **make_moons** (`src/moons.py`). 200 points, noise 0.1; 2 → 8 (ReLU) → 1
  (sigmoid), BCE; full-batch gradient descent, lr 0.5, 100 epochs; identical
  initial weights (He-normal, seed 42) for every implementation. Engine vs
  PyTorch float64 (same math, manual tensors) vs PyTorch float32 (`nn.Module`
  + `optim.SGD`). Each trained 5 times; median wall time; PyTorch warmed up
  first and limited to 1 thread (tensors are tiny).
- **Graphs and execution modes** (`src/graph_compile.py`). Lab 3 MLP
  (784-256-128-10). Autograd graph printed by walking `grad_fn.next_functions`;
  static graphs from `torch.fx.symbolic_trace` and `torch.jit.trace`.
  Eager vs `torch.jit.trace` vs `torch.jit.script` (both frozen) vs
  `torch.compile`: 20 warm-up calls, median of 200, batch 1 and 128, 14 threads.
  Layout: shape, dtype, stride and `is_contiguous()` of a 4096×4096 tensor,
  its transpose view and a strided slice; same operation on the view and on a
  contiguous copy (median of 30, matmul 5).
- Run everything: `python lab05/src/run_all.py`.

Hardware: Intel x86-64 laptop CPU (Family 6 Model 183, 14 torch threads),
Windows 11, Python 3.11.9, torch 2.3.1+cpu.

## 3. Results

### Engine vs PyTorch vs numerical ([`results/gradient_check.json`](results/gradient_check.json))

| Comparison (24 gradients: ∂/∂a, ∂/∂b, ∂/∂c) | Max absolute difference | < 1e−6 |
|---|---|---|
| engine vs PyTorch autograd | **0.0** (bit-identical) | yes |
| engine vs central differences | 1.9e−9 | yes |
| PyTorch vs central differences | 1.9e−9 | yes |

Forward value: 29.398023616037 in both. The graph had 65 nodes: 25 leaves
(24 inputs + the 0 that starts the sum), 8 `*`, 16 `+`, 8 `**2`, 8 `relu`.

**Accumulation.** For y = x³ + x² + x at x = 1.5, dy/dx = 3x² + 2x + 1 = 10.75.
The engine gives **10.75**; the version that overwrites gives **1.5** — it keeps
only the last path that reached x, so it is silently wrong without any error.

### make_moons, engine vs PyTorch ([`results/moons_timing.csv`](results/moons_timing.csv), [`results/moons_loss.png`](results/moons_loss.png))

| Implementation | Median of 5 runs (100 epochs) | per epoch | Final loss | Train acc. | Speed-up |
|---|---|---|---|---|---|
| Scalar engine (pure Python) | 21.24 s | 212 ms | 0.23638541 | 0.89 | 1× |
| PyTorch float64, manual tensors | **0.043 s** | 0.43 ms | 0.23638541 | 0.89 | **493×** |
| PyTorch float32, `nn.Module` + SGD | 0.067 s | 0.67 ms | 0.23638541 | 0.89 | 316× |

The loss curves of the engine and PyTorch float64 agree to 3.3e−16 at every
epoch — same algorithm, same numbers; only the speed differs. Runs varied by
less than 3% (engine 21.0–21.6 s).

![loss](results/moons_loss.png)

### Graphs of the small model ([`results/graph_inspection.txt`](results/graph_inspection.txt))

The **autograd graph** is recorded during the eager forward pass, from the
output back to the leaves: `SumBackward0 → AddmmBackward0 → ReluBackward0 →
AddmmBackward0 → … → AccumulateGrad (leaf (256, 784))`, with a `TBackward0`
for each transposed weight. This is the same structure as `Value._parents`,
only at tensor granularity: 3 `Addmm` nodes instead of 235k scalar products.
The **fx graph** has 8 nodes (`placeholder x → flatten → fc1 → relu → fc2 →
relu → fc3 → output`); the **TorchScript** graph shows the same ops
(`aten::flatten`, `aten::linear`, `aten::relu`) with the shapes, strides and
dtype recorded during tracing, e.g. `Float(1, 784, strides=[784, 1])`.

### Eager vs compiled/traced ([`results/eager_vs_compiled.csv`](results/eager_vs_compiled.csv))

`torch.compile` (default inductor backend) **does not work on this machine**:
`InvalidCxxCompiler: No working C++ compiler found` — inductor generates C++ for
the CPU and needs a compiler, which Windows does not have by default. As the
manual allows, tracing and scripting are used instead; in addition
`torch.compile(backend="aot_eager")` was measured, which captures the graph with
TorchDynamo + AOTAutograd but runs it with ordinary eager kernels (no code generation).

| Variant | Batch 1 (median of 200) | vs eager | Batch 128 | vs eager | Build / first call |
|---|---|---|---|---|---|
| eager | 0.074 ms | 1.00 | 0.449 ms | 1.00 | — |
| `torch.jit.trace` + freeze | 0.068 ms | 1.10 | **0.415 ms** | **1.08** | 0.01 s |
| `torch.jit.script` + freeze | **0.064 ms** | **1.15** | 0.422 ms | 1.06 | 0.006 s |
| `torch.compile(backend="aot_eager")` | 0.234 ms | 0.32 | 0.654 ms | 0.69 | 0.036 s |
| `torch.compile` (inductor) | — | — | — | — | fails: no C++ compiler |

All variants returned exactly the eager outputs (max difference 0.0).

### Tensor layout and non-contiguous views ([`results/contiguity_timing.csv`](results/contiguity_timing.csv), [`results/graph_and_layout.json`](results/graph_and_layout.json))

| Tensor | shape | dtype | stride | contiguous | shares storage |
|---|---|---|---|---|---|
| `a` | (4096, 4096) | float32 | (4096, 1) | yes | — |
| `a.t()` | (4096, 4096) | float32 | (1, 4096) | **no** | yes (view) |
| `a.t().contiguous()` | (4096, 4096) | float32 | (4096, 1) | yes | no (copy) |
| `a[:, ::2]` | (4096, 2048) | float32 | (4096, 2) | **no** | yes (view) |

`a.t().view(-1)` raises `RuntimeError` — `view` needs compatible strides;
`reshape` would silently copy.

| Operation | View | Contiguous copy | Non-contiguous view | Slow-down |
|---|---|---|---|---|
| elementwise `x*2+1` | transpose | 8.88 ms | 8.65 ms | 0.97× |
| row sum `x.sum(1)` | transpose | 3.23 ms | 9.29 ms | **2.88×** |
| matmul `x @ x` | transpose | 388 ms | 389 ms | 1.00× |
| elementwise `x*2+1` | strided slice | 4.37 ms | 5.73 ms | 1.31× |
| row sum `x.sum(1)` | strided slice | 1.39 ms | 2.78 ms | **2.00×** |
| `x.contiguous()` itself | transpose | — | 43.7 ms | — |
| `x.contiguous()` itself | strided slice | — | 3.4 ms | — |

## 4. Conclusions

1. **The engine is correct, and accumulation is the essential detail.** It
   matches PyTorch bit for bit and finite differences to 2e−9. Replacing `+=`
   with `=` in the local rules gives no error, only a wrong gradient (1.5
   instead of 10.75): any value used more than once — weights shared across
   samples in a batch, residual connections — needs the sum over all paths.
2. **A framework's speed comes from granularity, not from the algorithm.** The
   engine and PyTorch execute the same graph and produce the same loss to 1e−16,
   but the engine is ~500× slower: it creates ~12,000 Python objects and
   closures per epoch, one per scalar operation (~17 µs each). PyTorch records
   one node per *tensor* operation and runs the arithmetic in vectorised C++, so
   graph overhead is paid per tensor, not per number. The `nn.Module` + optimizer
   version is a bit slower than manual tensors at this tiny size — the
   abstraction costs per-call overhead.
3. **When compilation helps.** Capturing a static graph (trace/script) gave only
   5–15%, mostly at batch 1 where the Python dispatch cost of each operator is a
   large share of 0.07 ms; at batch 128 three large GEMMs dominate and there is
   nothing left to save. `aot_eager` was *slower* than eager (0.32× at batch 1):
   graph capture adds guards and wrappers, and without code generation there is
   no fusion to pay for them. Compilation pays off when (a) a model has many
   small, fusable operators (elementwise chains, normalisation, activations,
   attention) so fusion removes memory round-trips and launches, (b) the same
   shapes are run many times so the one-off compile cost (and recompile on a new
   shape) is amortised, and (c) the backend can generate code for the target
   (here it could not — no C++ compiler). For a 3-layer MLP that is already
   three BLAS calls, eager is fine.
4. **Layout matters for reductions, not for everything.** A transpose is free
   (stride swap, same storage) and elementwise ops and BLAS matmul handle it
   without loss — TensorIterator reorders the loop, BLAS has a transpose flag.
   A row sum over a transposed view is 2.9× slower because consecutive elements
   of a row are 16 KB apart (cache misses); a strided slice slows even an
   elementwise op by 1.3×. Calling `.contiguous()` costs a full copy (43.7 ms,
   5× the elementwise op), so it is worth it only if the copy is reused by
   several operations.
