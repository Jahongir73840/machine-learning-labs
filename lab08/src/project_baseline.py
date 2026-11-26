"""Individual project, trained baselines and metrics.json (Lab 8 milestone).

Baselines on the Lab 4 pipeline output (106 inputs here; 107 in Lab 4, see project_pipeline.py):
  1. LogisticRegression(max_iter=1000) - the Lab 4 reference.
  2. MLP n_features -> 128 -> 64 -> 1 (ReLU), BCEWithLogits with pos_weight = neg/pos,
     Adam 1e-3, batch 256, up to 30 epochs, early stopping on validation F1
     (patience 5), seed 42.
For both, the decision threshold is tuned on the validation split (max F1); the
test split is used once, at the end.
Systems metrics for the MLP: parameters, size on disk (model + preprocessor),
latency at batch 1 (model only, and end-to-end from a raw pandas row including
preprocessing), checked against the proposal's constraints (<= 50 ms, <= 5 MB).

    python lab08/src/project_baseline.py   -> lab08/results/project/metrics.json
"""
import copy
import io
import json
import statistics
import time

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn

from project_pipeline import OUT, SEED, build

LATENCY_BUDGET_MS, SIZE_BUDGET_BYTES = 50.0, 5 * 1024 * 1024


class TabularMLP(nn.Module):
    def __init__(self, n_in, h1=128, h2=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def best_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, p >= t) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def scores(y, p, thr):
    pred = (p >= thr).astype(int)
    return {"threshold": round(thr, 3), "f1": round(f1_score(y, pred), 4), "accuracy": round(accuracy_score(y, pred), 4),
            "precision": round(precision_score(y, pred), 4), "recall": round(recall_score(y, pred), 4),
            "roc_auc": round(roc_auc_score(y, p), 4)}


def median_ms(fn, runs=1000, warmup=50):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1000


def train_mlp(Xtr, ytr, Xval, yval):
    torch.manual_seed(SEED)
    model = TabularMLP(Xtr.shape[1])
    pos_weight = torch.tensor((ytr == 0).sum() / (ytr == 1).sum(), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
    Xv = torch.from_numpy(Xval)
    g = torch.Generator().manual_seed(SEED)
    best, best_f1, history, bad = None, -1.0, [], 0
    for epoch in range(1, 31):
        model.train()
        perm = torch.randperm(len(yt), generator=g)
        total = 0.0
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(Xv)).numpy()
        f1 = f1_score(yval, pv >= 0.5)
        history.append({"epoch": epoch, "train_loss": round(total / len(yt), 5), "val_f1_at_0.5": round(f1, 4)})
        if f1 > best_f1:
            best_f1, best, bad = f1, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= 5:
                break
    model.load_state_dict(best)
    return model.eval(), history


def main():
    pre, arrays, raw, info = build()
    (Xtr, ytr), (Xval, yval), (Xte, yte) = arrays["train"], arrays["val"], arrays["test"]

    # 1. logistic regression
    lr = LogisticRegression(max_iter=1000, random_state=SEED).fit(Xtr, ytr)
    thr_lr = best_threshold(yval, lr.predict_proba(Xval)[:, 1])
    lr_metrics = {"at_0.5": scores(yte, lr.predict_proba(Xte)[:, 1], 0.5),
                  "tuned_threshold": scores(yte, lr.predict_proba(Xte)[:, 1], thr_lr)}

    # 2. MLP
    model, history = train_mlp(Xtr, ytr, Xval, yval)
    with torch.no_grad():
        pval = torch.sigmoid(model(torch.from_numpy(Xval))).numpy()
        pte = torch.sigmoid(model(torch.from_numpy(Xte))).numpy()
    thr = best_threshold(yval, pval)
    mlp_metrics = {"at_0.5": scores(yte, pte, 0.5), "tuned_threshold": scores(yte, pte, thr)}

    # fairness slice: F1 by sex on the test split (tuned threshold)
    sex = raw["test"]["sex"].astype(str).to_numpy()
    slices = {s: {"rows": int((sex == s).sum()), "positive_rate": round(float(yte[sex == s].mean()), 4),
                  "f1": round(f1_score(yte[sex == s], pte[sex == s] >= thr), 4)} for s in np.unique(sex)}

    # systems metrics
    torch.save(model.state_dict(), OUT / "mlp_baseline.pt")
    joblib.dump(lr, OUT / "logreg_baseline.joblib")
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    model_bytes = buf.tell()
    joblib.dump(pre, OUT / "preprocessor.joblib")
    pre_bytes = (OUT / "preprocessor.joblib").stat().st_size
    torch.set_num_threads(1)  # proposal budget: single CPU core
    x1 = torch.from_numpy(Xte[:1])
    row = raw["test"].iloc[[0]]
    with torch.no_grad():
        model_ms = median_ms(lambda: model(x1))
        e2e_ms = median_ms(lambda: torch.sigmoid(model(torch.from_numpy(pre.transform(row).astype(np.float32)))),
                           runs=300)
    n_params = sum(p.numel() for p in model.parameters())
    metrics = {
        "project": "UCI Adult income >50K classifier (see lab06/proposal.md)",
        "data": {"pipeline": "lab08/src/project_pipeline.py -> lab04/src/pipeline.py", "n_features": int(Xtr.shape[1]),
                 "rows": {"train": int(len(ytr)), "val": int(len(yval)), "test": int(len(yte))},
                 "raw_sha256": info["raw_sha256"]},
        "baselines": {
            "logistic_regression": lr_metrics,
            "mlp_128_64": {**mlp_metrics, "epochs_trained": len(history), "best_epoch_history": history,
                                 "f1_by_sex_test": slices},
        },
        "primary_metric": {"name": "F1 (>50K), test, threshold tuned on validation",
                           "target": 0.67, "logreg": lr_metrics["tuned_threshold"]["f1"],
                           "mlp": mlp_metrics["tuned_threshold"]["f1"]},
        "system": {
            "mlp_params": n_params, "mlp_state_dict_bytes": model_bytes, "preprocessor_bytes": pre_bytes,
            "total_deploy_bytes": model_bytes + pre_bytes,
            "latency_ms_b1_model_only_1thread": round(model_ms, 4),
            "latency_ms_b1_end_to_end_incl_preprocessing_1thread": round(e2e_ms, 3),
            "budget_latency_ms": LATENCY_BUDGET_MS, "budget_size_bytes": SIZE_BUDGET_BYTES,
            "meets_latency_budget": e2e_ms <= LATENCY_BUDGET_MS,
            "meets_size_budget": model_bytes + pre_bytes <= SIZE_BUDGET_BYTES,
        },
        "torch_version": torch.__version__,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps({k: metrics[k] for k in ("primary_metric", "system")}, indent=1))


if __name__ == "__main__":
    main()
