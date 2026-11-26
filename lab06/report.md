# Lab 6: Training pipelines and project proposal

Reading: Reddi Ch. 8 (training-system architecture, data loading, optimization,
profiling, §8.7), Ch. 5 §5.5, Ch. 13 §13.3.

## 1. Goal

Turn the Lab 3 training code into a reproducible, config-driven pipeline with
checkpoints and experiment tracking, find where an epoch spends its time, study
how workers, batch size, optimizer and LR schedule change throughput, memory
and accuracy, check gradient accumulation and resuming, and write the
individual project proposal.

## 2. Method

- **Model.** Best Lab 3 model: the CNN (20,490 parameters, 89.6% test accuracy).
  Same data split as Lab 3 (55k train / 5k validation / 10k test, seed 42).
- **Pipeline** (`src/train.py`, `src/config.yaml`). One YAML config object holds
  everything that defines a run (seed, data mode, batch, workers, optimizer,
  scheduler, epochs, accumulation, checkpoint and MLflow settings). Any key can
  be overridden from the command line:
  `python lab06/src/train.py --set optim.name=sgd optim.lr=0.05 scheduler.name=cosine`.
  Every epoch writes `last.pt` atomically (temporary file, then rename) with
  model, optimizer, scheduler, history, MLflow run id and all RNG states,
  including the shuffling generator's. MLflow logs the flattened config as
  params, the YAML as an artifact, per-epoch metrics (`train_loss`, `val_loss`,
  `val_acc`, `lr`, `throughput`, …), and at the end `test_acc`, the history and
  the checkpoint as artifacts. MLflow store: `lab06/mlruns` (Git-ignored, export
  in [`results/mlflow_runs.csv`](results/mlflow_runs.csv)). Open the UI with
  `mlflow ui --backend-store-uri lab06/mlruns`.
- **Data paths.** `torchvision`: the Lab 3 pipeline, PIL image → `ToTensor` →
  `Normalize` for every sample. `memory`: the split is normalised once into a
  float32 tensor and `__getitem__` only indexes it. All training studies use
  `memory` (the fix motivated by the profile below).
- **Profiling** (`src/profile_epoch.py`). One full epoch (430 steps, batch 128,
  `num_workers=0`) under `torch.profiler`, each phase wrapped in
  `record_function`: `data_loading` (= `next(iterator)`), `forward`, `backward`
  (with `zero_grad`), `optimizer_step`.
- **Workers** (`src/workers.py`). `num_workers` ∈ {0, 1, 2, 4, 8} on the
  torchvision path: one epoch of the loader alone (plus time to first batch),
  one training epoch with workers re-created per epoch (the default), and the
  second epoch with `persistent_workers=True`. Reference: the same training
  epoch on in-memory data (pure compute).
- **Studies** (`src/studies.py`, each run = one `train.py` run = one MLflow run):
  batch size {32, …, 512} for 5 epochs, Adam 1e-3, each run in its own process;
  memory per batch size measured in a clean process (`src/mem_probe.py`);
  {SGD + momentum 0.9 (lr 0.05), Adam (lr 1e-3)} × {constant, StepLR(4, 0.3),
  CosineAnnealingLR(10), ReduceLROnPlateau(0.3, patience 1, on val loss)},
  10 epochs each; batch 256 vs batch 64 with 4 accumulation steps vs plain
  batch 64, 5 epochs; a 6-epoch run stopped after epoch 3, resumed in a new
  process, compared with an uninterrupted run.
- Run everything: `python lab06/src/run_all.py`.

Hardware: Intel x86-64 laptop CPU (14 torch threads), Windows 11, Python 3.11.9, torch 2.3.1+cpu.

## 3. Results

### Task 1: config-driven pipeline and MLflow ([`results/mlflow_runs.csv`](results/mlflow_runs.csv))

18 MLflow runs in experiment `lab06-fashion-cnn`, all with seed 42, full config as params.
Baseline run (`baseline`: Adam 1e-3, constant LR, batch 128, 10 epochs):
validation 0.9030, test **0.8986**. That is 0.3 points above Lab 3 (0.8958 after 5 epochs) because it trains for 10 epochs.

### Task 2: where an epoch goes ([`results/profile_breakdown.csv`](results/profile_breakdown.csv), [`results/profile_breakdown.png`](results/profile_breakdown.png))

| Phase | torchvision pipeline (Lab 3) | | in-memory tensors | |
|---|---|---|---|---|
| | time | share | time | share |
| data loading | 15.32 s | **62.0%** | 2.06 s | 23.2% |
| forward | 2.50 s | 10.1% | 2.43 s | 27.5% |
| backward | 6.32 s | 25.6% | 3.48 s | 39.3% |
| optimizer step | 0.57 s | 2.3% | 0.88 s | 10.0% |
| **epoch** | **24.7 s** | | **8.9 s** | |

![profile](results/profile_breakdown.png)

The top-ops table ([`profile_torchvision_top_ops.txt`](results/profile_torchvision_top_ops.txt))
shows where loading goes: 396k `aten::to` and 176k `aten::_to_copy` calls
(uint8 → float, one per image), 57k `aten::div` (Normalize). That is thousands of
tiny ops per batch, each with a fixed dispatch cost. Profiling slows these small calls
down more than big kernels (the unprofiled epoch takes 18–20 s, see below), so the
data share is somewhat overstated, but the order of magnitude holds. Backward
is dominated by `convolution_backward` (19% of the epoch).
Even in memory, 23% of the epoch is still "loading": the default sampler
indexes the dataset 128 times per batch and `collate` stacks the 128 tensors.
A batch sampler that slices the tensor once would remove most of that.

### Task 3: num_workers ([`results/num_workers.csv`](results/num_workers.csv), [`results/num_workers.png`](results/num_workers.png))

| num_workers | worker start-up | loader, steady state | train epoch (workers re-created) | train epoch (persistent workers) | bottleneck |
|---|---|---|---|---|---|
| 0 | 0.03 s | 8.88 s | 18.2 s | 18.2 s | data loading |
| 1 | 2.92 s | 10.70 s | 18.5 s | 18.0 s | data loading |
| 2 | 5.63 s | 7.55 s | 20.6 s | 8.4 s | data loading |
| 4 | 11.27 s | 3.60 s | 18.4 s | **6.8 s** | compute |
| 8 | 17.50 s | 1.60 s | 22.3 s | 13.8 s | compute |
| compute only (in-memory data) | | | 6.6 s | | |

![workers](results/num_workers.png)

**The bottleneck is data loading up to 2 workers, then compute.** With 0 workers the
loader alone needs 8.9 s per epoch versus 6.6 s of compute, and both run in sequence
→ 18 s. Workers overlap loading with compute; with 4 persistent workers the epoch is
6.8 s, essentially the compute-only time. Two Windows-specific effects
dominate the default setting. (1) Workers are started with `spawn`, so every
worker re-imports torch/torchvision: start-up grows by ~2.5–3 s per worker, and the
default `persistent_workers=False` pays this **every epoch**, which wipes out the
gain (18–22 s for every setting). (2) 8 workers compete with the 14 compute threads
for the same cores, so the persistent epoch gets slower again (13.8 s).

### Task 4: batch size ([`results/batch_size_study.csv`](results/batch_size_study.csv), [`results/batch_size_study.png`](results/batch_size_study.png))

| Batch | Optimizer steps / epoch | Throughput (samples/s) | Epoch time | Training memory, measured | Activations, analytic | Val acc (5 ep) | **Test acc (5 ep)** |
|---|---|---|---|---|---|---|---|
| 32 | 1,719 | 2,217 | 24.9 s | 23.6 MB | 5.2 MB | 0.9004 | **0.9017** |
| 64 | 860 | 2,817 | 19.6 s | 25.8 MB | 10.3 MB | 0.9036 | 0.9008 |
| 128 | 430 | 4,233 | 12.9 s | 42.8 MB | 20.7 MB | 0.8968 | 0.8914 |
| 256 | 215 | 5,618 | 9.8 s | 63.7 MB | 41.4 MB | 0.8918 | 0.8884 |
| 512 | 108 | **6,337** | 8.7 s | 102.2 MB | 82.7 MB | 0.8818 | 0.8779 |

Adam lr 1e-3 for every batch size, 5 epochs, in-memory data. Throughput is the
mean over epochs 2–5. **Memory** is measured separately (`src/mem_probe.py`): a fresh
process per batch size with model, Adam and one random batch, 5 training steps,
peak RSS (sampled every 1 ms) minus RSS before the first step. Inside the
training runs the RSS barely moved (+0–5 MB, columns `training_memory_mb` in
the CSV). Normalising the dataset had already freed ~450 MB that the allocator keeps,
and the activations fit into that. The process peak was ~695 MB for every batch size,
set by data loading. "Activations, analytic" counts the float32 tensors kept for
backward (conv/ReLU/pool outputs).
Throughput varies between runs on this laptop. An identical earlier run gave
2,313 / 5,420 / 7,747 / 6,145 / 8,207 samples/s. The trend (≈3× from 32 to 512)
is stable, the exact values are only good to ±30%.

![batch](results/batch_size_study.png)

### Task 5: LR schedules and optimizers, 10 epochs each ([`results/schedule_optimizer_study.csv`](results/schedule_optimizer_study.csv), [`results/schedule_optimizer_study.png`](results/schedule_optimizer_study.png))

| Optimizer | Schedule | Final LR | Best val acc | Final val acc | Final train loss | **Test acc** |
|---|---|---|---|---|---|---|
| SGD + momentum 0.9, lr 0.05 | constant | 0.05 | 0.9096 | 0.8986 | 0.2066 | 0.8959 |
| | StepLR(4, 0.3) | 0.0045 | 0.9158 | 0.9154 | 0.1648 | 0.9145 |
| | CosineAnnealingLR(10) | 0.0012 | 0.9166 | 0.9152 | **0.1563** | **0.9152** |
| | ReduceLROnPlateau | 0.015 | **0.9168** | 0.9136 | 0.1632 | 0.9093 |
| Adam, lr 1e-3 | constant (baseline) | 0.001 | 0.9072 | 0.9030 | 0.2078 | 0.8986 |
| | StepLR(4, 0.3) | 9e-5 | 0.9080 | 0.9074 | 0.2184 | 0.9018 |
| | CosineAnnealingLR(10) | 2.4e-5 | 0.9080 | 0.9058 | 0.2138 | 0.9016 |
| | ReduceLROnPlateau | 0.001 | 0.9072 | 0.9030 | 0.2078 | 0.8986 |

![schedules](results/schedule_optimizer_study.png)

### Task 6: gradient accumulation ([`results/grad_accum_study.csv`](results/grad_accum_study.csv), [`results/grad_accum_study.png`](results/grad_accum_study.png))

| Epoch | batch 256: train loss / val acc | batch 64 × 4 accumulation | plain batch 64 |
|---|---|---|---|
| 1 | 0.61749 / 0.8552 | 0.61749 / 0.8550 | 0.47522 / 0.8746 |
| 2 | 0.38181 / 0.8702 | 0.38189 / 0.8696 | 0.32385 / 0.8672 |
| 3 | 0.33845 / 0.8698 | 0.33850 / 0.8694 | 0.28127 / 0.8932 |
| 4 | 0.31140 / 0.8862 | 0.31143 / 0.8864 | 0.25733 / 0.8918 |
| 5 | 0.29376 / 0.8918 | 0.29371 / 0.8906 | 0.23905 / 0.9036 |
| optimizer steps / epoch | 215 | 215 | 860 |
| test accuracy | 0.8884 | 0.8890 | 0.9008 |

Maximum difference between batch 256 and 64 × 4: 8.3e−5 in training loss,
0.0012 in validation accuracy. The loss of each micro-batch is a sum divided by the
size of its accumulation group, so one optimizer step sees exactly the mean over
the same 256 samples. The sampler draws the same permutation for both, and the short
last group (216 samples) is weighted correctly. The remaining difference is floating-point
summation order.

### Task 7: interrupt and resume ([`results/resume_check.csv`](results/resume_check.csv), [`results/resume_check.png`](results/resume_check.png))

Process 1 ran with `train.stop_after_epoch=3` and exited after writing the
epoch-3 checkpoint (MLflow status `KILLED`). Process 2 started with
`train.resume=true`, restored model, optimizer, RNG and loader-generator state,
reopened the same MLflow run and trained epochs 4–6.

| Epoch | Segment | Train loss, uninterrupted | Train loss, interrupted + resumed | Val acc (both) |
|---|---|---|---|---|
| 1 | process 1 | 0.529488 | 0.529488 | 0.8476 |
| 2 | process 1 | 0.351112 | 0.351112 | 0.8704 |
| 3 | process 1 | 0.305030 | 0.305030 | 0.8878 |
| 4 | process 2 | 0.279297 | 0.279297 | 0.8854 |
| 5 | process 2 | 0.262454 | 0.262454 | 0.8968 |
| 6 | process 2 | 0.246642 | 0.246642 | 0.9030 |

Maximum absolute difference: **0.0**. The resumed curve does not just "continue
smoothly", it is bit-identical to the uninterrupted run.

![resume](results/resume_check.png)

### Task 8: individual project proposal

[`proposal.md`](proposal.md): UCI Adult income classifier (Lab 4 pipeline),
F1 ≥ 0.67, latency ≤ 50 ms, size ≤ 5 MB, planned optimization: int8
quantization (secondary: pruning).

## 4. Conclusions

1. **Profile before optimizing.** For this small CNN, 62% of an epoch was
   per-image preprocessing, not the network. Converting the dataset to a tensor
   once cut the epoch from ~20 s to ~9 s without touching the model. Workers can
   hide the same cost (6.8 s with 4 persistent workers), but on Windows only with
   `persistent_workers=True`: re-spawning them each epoch costs 3–17 s, more than
   they save. Too many workers steal cores from compute.
2. **Batch size trades steps for throughput.** Throughput grew ~3× from batch 32 to 512
   (per-step overhead such as Python dispatch, the optimizer step and data collation is shared by more
   samples). Memory grew linearly with the batch (24 → 102 MB, of which 5 → 83 MB are
   activations; the rest is weights, gradients, Adam moments and workspace). Accuracy after a fixed 5 epochs
   *fell* from 0.902 to 0.878, because with the same learning rate a larger batch takes
   16× fewer optimizer steps. A larger batch is cheaper per sample but needs a higher LR
   (linear scaling) or more epochs to reach the same accuracy. Here batch 64–128
   is the practical sweet spot.
3. **The schedule mattered more than the optimizer, and only for SGD.** Every
   decaying schedule improved SGD + momentum by 1.3–1.9 points over a constant LR
   (0.8959 → 0.9152 with cosine). It was the best configuration overall, ahead
   of every Adam run (≤ 0.9018). Adam with lr 1e-3 is already close to its
   10-epoch optimum, so decay adds only 0.3 points. ReduceLROnPlateau never fired
   for Adam (validation loss fell every epoch, patience 1), so that run is bit-identical
   to the baseline. A reactive schedule depends on the signal it monitors.
4. **Reproducibility needs state, not just a seed.** Gradient accumulation
   reproduces batch 256 to 1e−4 because loss scaling and sample order were
   handled exactly. Resuming is bit-identical only because the checkpoint also stores
   the optimizer moments, the scheduler and the RNG/shuffle-generator states.
   With only model weights, epoch 4 would see a different data order and a reset Adam.
