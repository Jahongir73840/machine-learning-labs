# Lab 2: A neural network from scratch

Reading: Reddi Ch. 3 §3.4, §§3.5.1–3.5.5, §3.6.

## 1. Goal

Build a two-hidden-layer neural network with NumPy only: forward pass,
cross-entropy, hand-derived backpropagation verified by numerical gradient
checking, a mini-batch SGD training loop, and a timing breakdown of the forward
and backward passes.

## 2. Method

- **Data.** `load_digits`: 1,797 images of 8×8 pixels (64 features), 10
  classes. Inputs divided by 16 (→ [0, 1]), labels one-hot. Stratified 70/30
  split, `random_state=42` → 1,257 train / 540 test.
- **Network design** (`src/nn.py`):

  | Layer | Operation | Weight shape | Bias shape |
  |---|---|---|---|
  | 1 | Z1 = X·W1 + b1, A1 = ReLU(Z1) | (64, W) | (W,) |
  | 2 | Z2 = A1·W2 + b2, A2 = ReLU(Z2) | (W, W) | (W,) |
  | 3 | Z3 = A2·W3 + b3, P = softmax(Z3) | (W, 10) | (10,) |

  W ∈ {16, 64}. Weights ~ N(0, 0.01) (std 0.01), biases 0.
  Parameters: 1,482 for W=16, 8,970 for W=64.
- **Gradients** (chain rule, B = batch size):
  dZ3 = (P − Y)/B; dW3 = A2ᵀdZ3; db3 = Σ dZ3;
  dZ2 = (dZ3·W3ᵀ) ⊙ 1[Z2>0]; dW2 = A1ᵀdZ2; db2 = Σ dZ2;
  dZ1 = (dZ2·W2ᵀ) ⊙ 1[Z1>0]; dW1 = XᵀdZ1; db1 = Σ dZ1.
  The softmax + cross-entropy pair collapses to the simple P − Y.
- **Gradient check** (`src/sanity_checks.py`): float64, fixed batch of 32
  training samples, W=64, 10 random weights spread over W1, W2, W3
  (3 + 3 + 3 + 1). Each weight nudged by ±1e-5, central difference
  (L(+) − L(−)) / 2e-5, relative error |a − n| / max(|a|, |n|).
  Weights with an exactly-zero gradient (W1 rows of pixels that are always 0
  in digits, dead ReLU units) are re-drawn because "0 = 0" proves nothing.
  L(+) − L(−) is computed from the logit difference with `log1p/expm1`
  (`nn.loss_difference`) — see result below for why.
- **Training** (`src/train.py`): reshuffle every epoch, mini-batch 32, 50
  epochs, plain SGD, loss logged every epoch. Grid lr ∈ {0.001, 0.01, 0.1} ×
  W ∈ {16, 64}; same initial weights for each configuration.
- **Timing** (`src/timing.py`): forward and backward timed separately,
  1 warm-up, median of 100 runs, batch 32 and the full train set (1,257).
- Run everything with `python lab02/src/run_all.py`.

## 3. Results

### Forward pass and initial loss ([`results/sanity_checks.json`](results/sanity_checks.json))

| W | Output shape | Max \|row sum − 1\| | Untrained loss | ln(10) |
|---|---|---|---|---|
| 16 | (1257, 10) | 4.4e-16 | 2.3026 | 2.3026 |
| 64 | (1257, 10) | 3.3e-16 | 2.3026 | 2.3026 |

### Gradient check — **10/10 below 1e-6 (required ≥ 9/10)**

| Weight | Analytic | Numerical | Relative error |
|---|---|---|---|
| W1[5,49] | +6.614594e-05 | +6.614594e-05 | 1.2e-12 |
| W2[41,28] | −3.318282e-05 | −3.318282e-05 | 3.7e-12 |
| W3[27,8] | +1.256054e-06 | +1.256054e-06 | 2.5e-12 |
| W1[12,6] | −4.404595e-06 | −4.404595e-06 | 1.1e-11 |
| W2[33,62] | +4.031874e-05 | +4.031874e-05 | 2.0e-13 |
| W3[47,7] | +4.107188e-06 | +4.107188e-06 | 1.1e-12 |
| W1[45,50] | +2.862507e-05 | +2.862507e-05 | 7.9e-12 |
| W2[32,8] | −1.523537e-07 | −1.523537e-07 | 2.2e-12 |
| W3[53,4] | +8.941146e-05 | +8.941146e-05 | 4.5e-14 |
| W2[23,11] | +5.022683e-06 | +5.022683e-06 | 3.3e-12 |

On a partly trained network (after 200 SGD steps) a fresh draw of 10 weights
also passes 10/10 (max relative error 1.3e-9).

For comparison, the *same* 10 weights checked with the naive
`loss(+) − loss(−)` pass only **5/10** (errors up to 8.7e-5). The cause is
floating point, not the gradients: with N(0, 0.01) initialisation the
gradients are 1e-7 … 1e-4, so the loss changes by ~1e-11 while the loss itself
is 2.3. Subtracting two numbers of size 2.3 that agree to 11 digits leaves
only ~5 correct digits (float64 has ~16). Computing the difference from the
logit change directly removes that cancellation.

### Training ([`results/training_results.csv`](results/training_results.csv), [`results/loss_curves.png`](results/loss_curves.png))

![loss curves](results/loss_curves.png)

| W | lr | Final train loss | Test accuracy |
|---|---|---|---|
| 16 | 0.001 | 2.3026 | 0.1019 |
| 16 | 0.01 | 2.3026 | 0.1019 |
| 16 | 0.1 | 1.5656 | 0.3259 |
| 64 | 0.001 | 2.3025 | 0.1019 |
| 64 | 0.01 | 2.3025 | 0.1019 |
| 64 | **0.1** | **0.1594** | **0.9389** |

### Timing ([`results/timing.csv`](results/timing.csv)) — median of 100 runs

| W | Batch | Forward | Backward | Bwd / Fwd time | Matmul FLOPs fwd / bwd | Bwd / Fwd FLOPs |
|---|---|---|---|---|---|---|
| 16 | 32 | 83 µs | 89 µs | 1.07 | 92 K / 119 K | 1.29 |
| 64 | 32 | 69 µs | 91 µs | 1.33 | 565 K / 868 K | 1.54 |
| 16 | 1257 | 1.07 ms | 1.26 ms | 1.17 | 3.6 M / 4.7 M | 1.29 |
| 64 | 1257 | 2.84 ms | 4.48 ms | **1.58** | 22.2 M / 34.1 M | **1.54** |

Backward FLOPs: for each layer one matmul for the weight gradient
(Aᵀ·dZ, same size as the forward matmul) plus one for the propagated gradient
(dZ·Wᵀ) for layers 3 and 2 (layer 1 does not need a gradient for X).

## 4. Conclusions

1. **Backpropagation is correct, but the check itself needs numerical care.**
   The analytic gradients match finite differences to ~1e-12. The naive check
   "failed" half the weights only because tiny initial weights give tiny
   gradients, and subtracting two almost-equal losses destroys precision. A
   failing gradient check can be a measurement problem, not a bug.
2. **Initialisation decided training more than learning rate or width.** With
   N(0, 0.01) every layer shrinks the signal ~100× (std 0.01 × √W), so the
   output is almost constant, the loss sits at ln(10) and gradients are tiny.
   With lr 0.001 and 0.01 the network never escaped this plateau in 50 epochs
   (10.2% test accuracy = always one class). Only lr = 0.1 escaped: after ~20
   epochs for W=64 (93.9% test accuracy) and only after ~42 epochs for W=16
   (32.6%), because the wider layer multiplies the signal by a larger √W. A
   He initialisation (std = √(2/fan_in)) would avoid the plateau.
3. **Backward costs more than forward, and matrix multiplication explains why.**
   The backward pass needs about 1.3–1.5× the matmul FLOPs of the forward
   pass (two matmuls per layer instead of one, except for the first layer). On
   the large batch the time ratio (1.58 for W=64) follows the FLOP ratio
   (1.54): matmuls dominate. On batch 32 the matmuls are so small that
   NumPy's per-call overhead dominates — W=16 and W=64 take about the same
   time (69–91 µs) despite 6× different FLOPs. Batching is what turns this
   into matmul-bound, efficient work.
