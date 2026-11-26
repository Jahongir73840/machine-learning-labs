# Lab 7: Compression: pruning and distillation

Reading: Reddi Ch. 9 (efficiency principles, system trade-offs), Ch. 10 §10.3, §10.4.

## 1. Goal

Train an oversized CNN, then make it cheaper in two ways: magnitude pruning
(unstructured global and per-layer, and structured filter pruning) and knowledge
distillation into a ~100k-parameter student. Check honestly what each method
saves: accuracy, parameters, bytes on disk, FLOPs, latency, energy.

## 2. Method

- **Data.** Fashion-MNIST, the same split as Labs 3 and 6 (55k/5k/10k, seed 42),
  normalised once into in-memory tensors.
- **Baseline** (`src/baseline.py`). `BigCNN`: Conv(1,32,3)-ReLU-MaxPool →
  Conv(32,64,3)-ReLU-MaxPool → Linear(3136, 300)-ReLU → Linear(300, 10);
  **962,926 parameters** (fc1 alone 941,100 = 98%). 10 epochs, Adam 1e-3, batch 128.
- **Unstructured pruning** (`src/prune.py`). Prunable tensors: weights of conv1,
  conv2, fc1, fc2 (biases kept). Weights ranked by |w|; masks for sparsity
  {0, 0.25, 0.5, 0.75, 0.9, 0.95}, **global** (one threshold over all
  prunable weights) and **per layer** (the same fraction from each layer).
  Accuracy right after masking (one-shot) and after **3 epochs of fine-tuning
  with the mask fixed**: gradients of pruned weights are zeroed and the mask is
  re-applied after every optimizer step. Every level starts from the same baseline,
  and sparsity 0 is fine-tuned too as a fair control.
- **Structured pruning.** In conv1 and conv2, remove the 10/25/50% of filters
  with the smallest L2 norm and *rebuild a smaller network*: conv2 loses the
  matching input channels, fc1 the 49 columns of every removed conv2 channel.
  Then fine-tune 3 epochs.
- **Latency and size** (`src/latency_size.py`). Whole models on dense PyTorch
  kernels (median of 200 runs at batch 1, 100 at batch 64, 14 threads). fc1 as a
  dense GEMM vs `torch.sparse` CSR matmul at sparsity 0–0.99. Size of the
  state_dict saved dense, as sparse COO, CSR (int64 and int32 indices), and gzip
  of the dense file.
- **Distillation** (`src/distill.py`, `src/distill_seeds.py`). Teacher = the
  baseline, frozen. Student `StudentCNN`: Conv(1,16)-pool → Conv(16,32)-pool →
  Linear(1568, 64)-ReLU → Linear(64, 10), **105,866 parameters**.
  Loss = α·CE(student, labels) + (1−α)·T²·KL(p_teacherᵀ ‖ p_studentᵀ) with
  pᵀ = softmax(logits/T), **T = 4, α = 0.5**. Implemented as
  `F.kl_div(log_softmax(s/T), softmax(t/T), reduction="batchmean")`, i.e. the
  teacher distribution is the target, as in Hinton et al. and PyTorch. (The manual writes
  the two arguments in the other order; the reverse KL would make the student
  mode-seeking and is not the standard distillation loss.) Plain and distilled
  students: same seed, same initial weights, same data order, 10 epochs, Adam 1e-3.
  Repeated for seeds 1, 2, 3.
- **Efficiency table** (`src/summary.py`). Energy: CodeCarbon
  `OfflineEmissionsTracker` around 2,000 batch-64 inferences (128k images).
- Run everything: `python lab07/src/run_all.py`.

Hardware: 13th Gen Intel Core i7-13650HX (14 torch threads), Windows 11,
Python 3.11.9, torch 2.3.1+cpu.

## 3. Results

### Baseline ([`results/baseline.json`](results/baseline.json))

| Parameters | Size (state_dict) | FLOPs / image | Latency b=1 | Latency b=64 | Val acc | **Test acc** | Train time |
|---|---|---|---|---|---|---|---|
| 962,926 | 3.76 MB | 9.56 M | 0.86 ms | 7.44 ms | 0.9210 | **0.9214** | 250 s (10 epochs) |

### Pruning ([`results/pruning.csv`](results/pruning.csv), [`results/sparsity_curves.png`](results/sparsity_curves.png))

| Sparsity | Global: one-shot | Global: fine-tuned | Per layer: one-shot | Per layer: fine-tuned | Non-zero params |
|---|---|---|---|---|---|
| 0 | 0.9214 | 0.9203 | 0.9214 | 0.9203 | 962,926 |
| 0.25 | 0.9218 | 0.9182 | 0.9150 | 0.9194 | 722,296 |
| 0.50 | 0.9222 | 0.9207 | 0.8220 | 0.9231 | 481,666 |
| 0.75 | 0.9157 | **0.9243** | 0.2029 | 0.9213 | 241,036 |
| 0.90 | 0.8513 | **0.9220** | 0.1809 | 0.8943 | 96,658 |
| 0.95 | 0.6996 | **0.9212** | 0.1032 | 0.8550 | 48,532 |

| Structured: filters removed | conv1 / conv2 filters | Parameters | One-shot | Fine-tuned |
|---|---|---|---|---|
| 10% | 29 / 58 | 871,396 (−9.5%) | 0.9194 | 0.9220 |
| 25% | 24 / 48 | 719,566 (−25.3%) | 0.8797 | 0.9199 |
| 50% | 16 / 32 | 478,510 (−50.3%) | 0.7944 | 0.9180 |

![sparsity](results/sparsity_curves.png)

Sparsity per layer chosen by the **global** threshold at 90%: conv1 17%,
conv2 68%, fc1 **90.5%**, fc2 74%. At 95%: 23% / 80% / 95.4% / 83%.

### Latency and size ([`results/latency_size.csv`](results/latency_size.csv), [`results/sparse_kernel_fc1.csv`](results/sparse_kernel_fc1.csv))

Whole model on dense PyTorch kernels:

| Model | Non-zero params | Latency b=1 | Latency b=64 | Dense file | Sparse COO | CSR int64 | CSR int32 | gzip(dense) |
|---|---|---|---|---|---|---|---|---|
| baseline | 962,926 | 1.02 ms | 7.84 ms | 3,764 KB | 18,804 KB | 11,289 KB | 7,527 KB | 3,500 KB |
| unstructured global 90% | 96,658 | 1.02 ms | 7.97 ms | 3,764 KB | 1,885 KB | 1,137 KB | 760 KB | **654 KB** |
| unstructured global 95% | 48,532 | 0.95 ms | 8.05 ms | 3,764 KB | 945 KB | 573 KB | **384 KB** | 443 KB |
| structured 25% | 719,566 | 0.96 ms | 6.40 ms | 2,814 KB | — | — | — | 2,618 KB |
| structured 50% | 478,510 | **0.79 ms** | **4.44 ms** | **1,872 KB** | — | — | — | 1,746 KB |

fc1 alone (3136 → 300), dense GEMM vs CSR sparse matmul, median of 200:

| Sparsity of fc1 | b=1 dense | b=1 CSR | CSR speed-up | b=64 dense | b=64 CSR | CSR speed-up |
|---|---|---|---|---|---|---|
| 0 | 0.105 ms | 0.535 ms | 0.20× | 0.713 ms | 1.147 ms | 0.62× |
| 0.50 | 0.114 ms | 0.325 ms | 0.35× | 0.683 ms | 0.691 ms | 0.99× |
| 0.75 | 0.119 ms | 0.243 ms | 0.49× | 0.769 ms | 0.438 ms | 1.76× |
| 0.90 | 0.113 ms | 0.204 ms | 0.55× | 0.722 ms | 0.297 ms | 2.43× |
| 0.95 | 0.111 ms | 0.179 ms | 0.62× | 0.710 ms | 0.225 ms | 3.16× |
| 0.99 | 0.115 ms | 0.136 ms | 0.84× | 0.662 ms | 0.154 ms | 4.29× |

**Why unstructured sparsity rarely speeds up dense CPU kernels.** A masked model
still stores and multiplies every zero: `nn.Linear`/`nn.Conv2d` call dense
GEMM (oneDNN/MKL), whose cost depends on the matrix *shape*, not on its values.
The 90%-sparse model is therefore exactly as fast as the dense one (1.02 vs 1.02 ms).
Using the sparsity needs a sparse format and kernel, and those pay for it:
(1) every non-zero carries an index (CSR int64 = 12 bytes per float32 value),
so the dense matrix is cheaper below ~67% sparsity in bytes and below ~50% in time;
(2) access to x is indirect and irregular (gather through column indices), so
SIMD lanes and cache lines are poorly used, while dense GEMM streams contiguous
blocks at near-peak FLOPs; (3) at batch 1 the work is so small that per-call
overhead dominates, and CSR is *slower at every sparsity*, even 99%.
In addition, the convolutions, where most of the FLOPs are, received little sparsity from
the global threshold (conv1 17%), and PyTorch has no sparse convolution kernel on CPU.
Structured pruning avoids all of this: it produces a smaller *dense*
network, so the same kernels do less work. 50% of the filters → 1.77× faster at batch 64 and
1.30× at batch 1, half the file.

### Distillation ([`results/distillation.json`](results/distillation.json), [`results/distillation_seeds.csv`](results/distillation_seeds.csv))

| Model | Params | Size | FLOPs/image | Latency b=1 | Latency b=64 | Train time (10 ep) | Test acc (seed 42) |
|---|---|---|---|---|---|---|---|
| Teacher (baseline) | 962,926 | 3,764 KB | 9.56 M | 1.02 ms | 7.84 ms | 250 s | 0.9214 |
| Student, labels only | 105,866 | 416 KB | 2.23 M | 0.68 ms | 3.96 ms | 94 s | **0.9088** |
| Student, distilled | 105,866 | 416 KB | 2.23 M | 0.69 ms | 4.29 ms | 153 s | 0.9051 |

Seed 42 alone suggested distillation *hurts* (−0.37 pp), so both students were
trained again with seeds 1, 2, 3 (same init and data order within a seed):

| Seed | Student, labels only | Student, distilled | KD − plain |
|---|---|---|---|
| 42 | 0.9088 | 0.9051 | −0.37 pp |
| 1 | 0.9055 | 0.9084 | +0.29 pp |
| 2 | 0.9124 | 0.9121 | −0.03 pp |
| 3 | 0.9053 | 0.9101 | +0.48 pp |
| **mean ± std** | **0.9080 ± 0.0033** | **0.9089 ± 0.0030** | **+0.09 ± 0.37 pp** |

The difference is smaller than the seed-to-seed spread of either student, so
over 4 seeds distillation gives **no measurable gain** here
([`results/distillation_seeds_summary.json`](results/distillation_seeds_summary.json)).
Size, FLOPs and latency are identical by construction (same architecture).
Distillation only costs training time: the teacher forward pass on every batch makes
training 63% longer.

### Efficiency pillars, Ch. 9 ([`results/efficiency_pillars.csv`](results/efficiency_pillars.csv))

| Variant | **Data**: images seen in training | Supervision | **Model**: params (non-zero) | Size, best format | Test acc | **Compute**: FLOPs/image executed (non-zero) | Latency b=1 / b=64 | **Energy**: mJ per image (CPU+RAM) |
|---|---|---|---|---|---|---|---|---|
| Baseline CNN | 550k | labels | 962,926 | 3,764 KB | 0.9214 | 9.56 M | 1.02 / 7.84 ms | 11.9 |
| Unstructured global 90% + FT | 715k | labels | 962,926 (96,658) | 760 KB (CSR int32) | **0.9220** | 9.56 M (2.89 M) | 1.02 / 7.97 ms | 11.0 |
| Structured 50% filters + FT | 715k | labels | 478,510 | 1,872 KB | 0.9180 | 2.98 M | 0.79 / 4.44 ms | 6.4 |
| Student, labels only | 550k | labels | 105,866 | **416 KB** | 0.9088 | **2.23 M** | **0.68 / 3.96 ms** | **6.2** |
| Student, distilled | 550k (+550k teacher passes) | labels + soft targets | 105,866 | 416 KB | 0.9051 | 2.23 M | 0.69 / 4.29 ms | 6.4 |

Energy caveat: CodeCarbon could not read hardware power counters on this Windows
laptop and used a constant CPU power of 42.5 W (TDP-based) plus 8.9 W for RAM, so
these numbers are *time × constant power*. They rank the variants like batch-64
latency does and cannot show that sparse or int8 arithmetic draws less power per second.
Pruned and student models also differ in data cost: pruning needed 3 extra epochs
(+30% images), and distillation needed a teacher forward pass on every training batch
(+63% training time, 153 s vs 94 s).

## 4. Conclusions

1. **The baseline was heavily over-parameterised.** Global magnitude pruning
   removed 95% of the weights and, after 3 epochs of fine-tuning, matched the
   dense model (0.9212 vs 0.9214; 0.9243 at 75%). One-shot pruning without
   fine-tuning collapses beyond 75–90%. **Global beats per-layer** because it sends
   most of the pruning to fc1 (90.5%) and spares the small, sensitive conv1
   (17%). Per-layer pruning at 90% leaves conv1 with 29 of 288 weights and loses
   2.8 points even after fine-tuning (0.8943).
2. **Storage and latency are different savings.** 90% unstructured sparsity cut
   the file 5× (760 KB CSR int32, 654 KB gzip) but **changed latency by 0%**, because
   dense kernels multiply zeros. A sparse kernel won only for one layer at batch 64
   and ≥ 75% sparsity, and lost at batch 1 at any sparsity. Structured pruning saved
   less storage per removed weight but was the only pruning that made the model
   faster (1.77× at batch 64), because it changes shapes and not values.
3. **Distillation did not beat the plain student here.** Over 4 seeds the distilled student scored
   0.9089 ± 0.0030 vs 0.9080 ± 0.0033 for the plain one (+0.09 pp, well inside
   noise). A single seed would have reported "−0.37 pp", and another single seed "+0.48 pp".
   Small differences need several seeds. Likely reasons for no gain: the
   teacher is only 1.3 points better than the student, Fashion-MNIST labels are
   already clean and 55k examples are plenty for a 106k-parameter CNN, so soft targets add
   little information. Distillation pays most when the capacity gap is large, labels are
   noisy or data is scarce. Its training cost (+63% time) was certain, its benefit was not.
4. **By pillar, the most efficient model was the smallest dense one.** The plain
   ~106k-parameter student is 9× smaller than the baseline, has 4.3× fewer FLOPs,
   is 2× faster at batch 64 and uses ~half the energy per image, for −1.3 points of accuracy.
   If accuracy must stay at baseline level, the 90%-sparse model is best for *storage*
   (5× smaller, +0.06 points) and structured 50% for *latency* (1.8× faster, −0.3 points).
   The two compose (structured first, then unstructured on fc1, then
   quantization, Lab 8). Efficiency gains are only real on the axis the
   hardware and kernels can exploit.
