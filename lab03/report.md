# Lab 3: Architectures and their costs

Reading: Reddi Ch. 4 §4.2, §4.3, §4.5, §4.6, §4.7.

## 1. Goal

Implement an MLP, a CNN and an attention (Transformer) model for Fashion-MNIST,
count their parameters and FLOPs by hand and with profiling tools, measure
inference latency, train them under the same budget and explain the
accuracy/cost trade-offs.

## 2. Method

- **Data** (`src/data.py`): `torchvision.datasets.FashionMNIST`,
  `ToTensor()` + `Normalize((0.2860,), (0.3530,))`. Official 60k train split
  into 55k train / 5k validation (`random_split`, seed 42); official 10k test.
  Batch size 128. Seeds 42 for `random`, NumPy, torch and CUDA.
- **Models** (`src/models.py`), exactly as specified:
  - MLP: Flatten 784 → Linear 256 → ReLU → Linear 128 → ReLU → Linear 10.
  - CNN: Conv(1,16,3,p1) → ReLU → MaxPool2 → Conv(16,32,3,p1) → ReLU →
    MaxPool2 → Flatten → Linear(1568, 10).
  - Attention: 16 non-overlapping 7×7 patches → Linear(49, 64) → 2 ×
    `TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128)` →
    mean pool → Linear(64, 10). Added a learnable positional embedding (16×64,
    1,024 parameters): without it self-attention cannot tell where a patch came
    from. Dropout 0 to keep the comparison deterministic.
- **Cost** (`src/cost.py`): parameters with `torchinfo.summary`; FLOPs of one
  layer of each type by hand (FLOPs = 2 × MACs), compared with
  `thop.profile` (which returns MACs, so ×2). Latency on CPU in `eval()` +
  `no_grad()`: warm-up, then median of 100 runs at batch 1 and 20 runs at
  batch 128. torch used 14 CPU threads.
- **Training** (`src/train.py`): 5 epochs, Adam, lr 1e-3, batch 128,
  cross-entropy, same seed before each model.
- **Plots** (`src/plots.py`): accuracy vs parameters and vs latency.
- Run everything with `python lab03/src/run_all.py`.

## 3. Results

### Parameters ([`results/torchinfo_*.txt`](results/))

| Model | Parameters | Within 100k–150k target? |
|---|---|---|
| MLP | 235,146 | no — above |
| CNN | 20,490 | no — below |
| Attention | 71,818 | no — below |

The architectures prescribed by the manual do not land in the 100k–150k band;
they were kept as specified rather than resized, so "similar size" holds only
to within an order of magnitude. Hand check: MLP = 784·256+256 + 256·128+128 +
128·10+10 = 235,146; CNN = 160 + 4,640 + 15,690 = 20,490; Attention = 3,200
(patch proj) + 1,024 (pos) + 2 × 33,472 (encoder layer) + 650 (head) = 71,818.
All three match torchinfo exactly.

### Hand-calculated vs measured FLOPs ([`results/flops_hand_vs_thop.csv`](results/flops_hand_vs_thop.csv))

| Layer (one sample) | Formula | Hand FLOPs | thop × 2 | Gap |
|---|---|---|---|---|
| MLP Linear(784→256) | 2·in·out | 401,408 | 401,408 | 0% |
| CNN Conv2d(16→32, 3×3) on 14×14 | 2·K²·Cin·Cout·Hout·Wout | 1,806,336 | 1,806,336 | 0% |
| Attention encoder layer | see below | 1,114,112 | **0** | **−100%** |

Attention encoder layer by hand (seq = 16, d = 64, ff = 128):
QKV projections 2·16·64·3·64 = 393,216; scores QKᵀ 2·16²·64 = 32,768;
attention × V 2·16²·64 = 32,768; output projection 2·16·64·64 = 131,072;
feed-forward 2·16·64·128 × 2 = 524,288; total **1,114,112**.

Whole models (thop × 2): MLP 469,504 (= hand total), CNN 2,063,488 (= hand
total of the two convs + linear), Attention **101,632** — only the patch
projection and the head. By hand the attention model is
100,352 + 2 × 1,114,112 + 1,280 = **2,329,856 FLOPs**, i.e. thop misses 96%.

**Why the gap.** thop counts FLOPs with forward hooks on leaf modules whose type
it knows. `nn.TransformerEncoderLayer` / `nn.MultiheadAttention` have no thop
rule, and in `eval()` + `no_grad()` PyTorch runs the encoder through a fused
"fast path" kernel, so even the inner `nn.Linear` hooks never fire → 0. Counting
with my own hooks in train mode (Python path) finds 524,288 FLOPs — only the
feed-forward `Linear`s: the QKV projection is a raw weight inside
`MultiheadAttention`, the output projection is called functionally, and QKᵀ and
attn × V are plain matmuls with no module. Adding the QKV projection
analytically gives 917,504; the remaining 196,608 are the output projection and
the two attention matmuls. thop is also blind to ReLU, pooling, softmax and
LayerNorm, which are small here. Tools that count by module types silently
under-count anything implemented as functional ops.

### Accuracy and latency ([`results/tradeoff_table.csv`](results/tradeoff_table.csv))

| Model | Params | FLOPs/sample (hand) | Test acc. | Latency b=1 (median of 100) | Latency b=128 (median of 20) | Per-sample at b=128 | Train time, 5 epochs |
|---|---|---|---|---|---|---|---|
| MLP | 235,146 | 0.47 M | 0.8795 | **0.19 ms** | **2.83 ms** | **0.022 ms** | 95 s |
| CNN | **20,490** | 2.06 M | **0.8958** | 0.77 ms | 7.10 ms | 0.055 ms | 254 s |
| Attention | 71,818 | 2.33 M | 0.8617 | 2.72 ms | 7.45 ms | 0.058 ms | 302 s |

Validation accuracy after epoch 5: MLP 0.8814, CNN 0.8960, Attention 0.8610
([`results/training_history.csv`](results/training_history.csv)).

![trade-offs](results/tradeoffs.png)

Separate plots: [`accuracy_vs_params.png`](results/accuracy_vs_params.png),
[`accuracy_vs_latency.png`](results/accuracy_vs_latency.png).

## 4. Conclusions

1. **Parameters, FLOPs and latency measure different things.** The CNN has 11×
   fewer parameters than the MLP but 4.4× more FLOPs, because each 3×3 kernel
   is reused at every spatial position (weight sharing, §4.3). The MLP is the
   opposite: every weight is used exactly once per sample. So the MLP is
   memory-heavy and compute-light, the CNN compute-heavy and memory-light.
   Neither number alone predicts latency.
2. **The CNN is the most cost-effective architecture here.** It is the most
   accurate (89.6%) and the smallest (20k parameters, ~80 KB in float32), so it
   wins on accuracy per parameter and per byte of memory traffic. Its regular,
   local access pattern (§4.6–4.7) maps well onto im2col/GEMM. The MLP is the
   choice when latency at batch 1 dominates (0.19 ms, 4× faster than the CNN)
   and 1.6 points of accuracy can be given up. Attention is dominated on every
   axis at this scale: lowest accuracy (86.2%), highest latency, and 16 tokens
   are too few for global attention to pay for its cost — its advantage needs
   more data, more epochs and longer sequences.
3. **Batch 1 latency is overhead, batch 128 is arithmetic.** At batch 1 the
   attention model takes 14× longer than the MLP despite similar FLOPs per
   layer, because it launches many small operators (reshape, 4 heads, softmax,
   LayerNorm × 2 layers) and each has a fixed cost. At batch 128 that overhead
   is shared: the per-sample time of CNN and attention almost converges
   (0.055 vs 0.058 ms), close to their ratio of FLOPs (2.06 M vs 2.33 M). And
   profilers can be badly wrong: thop reported 4% of the attention model's real
   FLOPs, so hand calculation is a necessary check, not a formality.
