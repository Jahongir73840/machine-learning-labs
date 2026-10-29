# Lab 1: Environment and first system measurements

Reading: Reddi Ch. 1 §§1.4–1.6, Ch. 2 §§2.2–2.5, 2.8–2.9, Ch. 12 §§12.4, 12.7.

## 1. Goal

Set up a reproducible, pinned Python environment, train two baseline classifiers
on Breast Cancer Wisconsin, measure what they cost as *systems* (training time,
single-sample latency, size on disk, peak memory) and decide on which deployment
tier (Cloud, Edge, Mobile, TinyML) each model could run.

## 2. Method

- **Environment.** Isolated `venv`, packages from the repository
  `requirements.txt`. `src/print_versions.py` prints Python and every package
  version to [`results/versions.txt`](results/versions.txt). Only deviation from
  the manual: `pyarrow==15.0.2` instead of 16.1.0, because `mlflow==2.14.1`
  requires `pyarrow<16` and pip cannot resolve the manual's set (see root README).
- **Data.** `load_breast_cancer(return_X_y=True)`: 569 samples, 30 features.
  Stratified 70/30 split, `random_state=42` → 398 train / 171 test.
  Seeds: `random.seed(42)`, `np.random.seed(42)`; torch is seeded only if it is
  already loaded, because importing torch just to seed it adds ~120 MB to the
  process RSS and would distort the memory measurement of the sklearn models.
- **Models.** `LogisticRegression(max_iter=1000, random_state=42)` and
  `RandomForestClassifier(n_estimators=100, random_state=42)`.
- **Measurement protocol** (`src/measure.py`):
  - training time: 1 warm-up fit, then the median of 5 timed fits (`time.perf_counter`);
  - single-sample inference: 1 warm-up, then the median of 100 `predict()` calls on one test row;
  - model size: `joblib.dump` to `results/model_<name>.joblib`, bytes on disk;
  - peak memory: `memory_profiler.memory_usage` samples the process RSS every
    1 ms during the call. Reported both as absolute peak RSS and as the increase
    over the RSS just before the call.
- **Deployment fit.** A model fits a tier if latency ≤ budget, size ≤ budget and
  peak memory ≤ the tier's upper memory bound. Checked twice: (a) for the whole
  Python process as measured, (b) for the model alone (size on disk + inference
  memory increase), i.e. assuming a lean runtime.
- Run everything with `python lab01/src/run_all.py`.

Hardware: Intel x86-64 laptop CPU (Family 6 Model 183), Windows 11, Python 3.11.9.

## 3. Results

### Accuracy ([`results/baseline_accuracy.csv`](results/baseline_accuracy.csv))

| Model | Test accuracy |
|---|---|
| Logistic Regression | **0.9415** |
| Random Forest (100 trees) | 0.9357 |

### System cost ([`results/system_cost.csv`](results/system_cost.csv))

| Model | Train time (median of 5) | Inference latency, 1 sample (median of 100) | Size on disk | Peak RSS train / infer | RSS increase train / infer |
|---|---|---|---|---|---|
| Logistic Regression | 0.355 s | **0.035 ms** | **1,055 B (1.03 KB)** | 109.1 / 109.2 MB | 0.05 / 0.01 MB |
| Random Forest | **0.128 s** | 1.852 ms | 290,889 B (284.07 KB) | 109.6 / 109.7 MB | 0.01 / 0.01 MB |

### Deployment fit ([`results/deployment_fit.csv`](results/deployment_fit.csv))

Budgets: Cloud mem ≥ 1 GB, ≤ 100 ms, ≤ 500 MB · Edge 256–1024 MB, ≤ 50 ms, ≤ 50 MB ·
Mobile 64–256 MB, ≤ 20 ms, ≤ 10 MB · TinyML ≤ 256 KB, ≤ 10 ms, ≤ 100 KB.

| Model | Cloud | Edge | Mobile | TinyML (Python process) | TinyML (model only) |
|---|---|---|---|---|---|
| Logistic Regression | yes | yes | yes | no — 109 MB RSS ≫ 256 KB | **yes** — 1 KB, 0.035 ms |
| Random Forest | yes | yes | yes | no — 110 MB RSS, 284 KB file | no — 284 KB > 100 KB |

**Argument.** Both models are far inside the Cloud, Edge and Mobile budgets:
the slowest latency (1.85 ms) is 10× under the strictest non-Tiny budget
(Mobile, 20 ms), the largest file (284 KB) is 36× under 10 MB, and the whole
Python process (≈110 MB) fits even the Mobile range (64–256 MB). TinyML is
where they separate. As measured, neither fits, because the CPython +
NumPy + scikit-learn runtime alone needs ~110 MB — about 430× the 256 KB
budget. Looking at the model alone, logistic regression is just 31 weights
(30 coefficients + bias, ~1 KB with pickle overhead, ~124 B as raw float32)
and one dot product, so ported to C it fits a microcontroller easily. The random
forest is 100 trees with thousands of nodes: 284 KB on disk is already 2.8× the
100 KB size budget, before any runtime.

## 4. Conclusions

1. **Accuracy does not choose the deployment tier; cost does.** The two models
   differ by only 0.6 percentage points in accuracy (one test sample out of 171),
   yet the random forest is 276× larger and 53× slower per prediction. For this
   problem the linear model is the better *system*, and it is the only one that
   could reach TinyML.
2. **The runtime, not the model, dominates memory.** The memory increase caused
   by training or predicting was below 0.2 MB for both models, while the process
   RSS was ~110 MB. In a resource budget you must count the interpreter and
   libraries; that alone excludes Python from TinyML regardless of the model.
3. **"Simple" is not always "fast to train", and measurement protocol matters.**
   Logistic regression trained *slower* than the 100-tree forest (0.36 s vs
   0.13 s) because with unscaled features lbfgs reaches `max_iter=1000` without
   converging (scikit-learn raises a ConvergenceWarning); scaling the inputs
   would fix it. Single runs varied by up to 27% around the median (RF 0.119–0.163 s), which is
   why the median after a warm-up is reported and not one timing.
