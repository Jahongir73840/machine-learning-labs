"""Lab 4: reproducible, leakage-free data pipeline for UCI Adult.

One command runs everything:  python lab04/src/pipeline.py

Steps
  1. ingest     - fetch_openml(adult, v2); keep an unmodified raw copy; log shape
  2. validate   - schema types, ranges, missing values, unknown categories, duplicates
                  (violations are reported, rows are never silently dropped)
  3. split      - 70/30 stratified BEFORE any cleaning
  4. clean      - drop exact duplicates from train only; impute/clip/encode fitted on train only
  5. features   - capital_net, hours_per_age; LogisticRegression with vs without
  6. label QA   - duplicate-conflict audit + data-dictionary check of 50 random rows
  7. hash       - SHA256 of the processed dataset, stored with the config YAML
"""
import hashlib
import json
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import print_versions  # noqa: E402
from schema import (ALLOWED, CATEGORY_COLUMNS, EDUCATION_NUM, FEATURES, INT_COLUMNS,  # noqa: E402
                    MISSING_TOKEN, RANGES, TARGET)
from transforms import DerivedFeatures, PercentileClipper, QuestionMarkToNaN  # noqa: E402

SEED = 42
LAB_DIR = Path(__file__).resolve().parents[1]
REPO = LAB_DIR.parent
DATA = REPO / "data"
RAW_DIR = DATA / "raw"
PROCESSED_DIR = DATA / "processed"
RESULTS = LAB_DIR / "results"
for d in (RAW_DIR, PROCESSED_DIR, RESULTS):
    d.mkdir(parents=True, exist_ok=True)

CONFIG = {
    "seed": SEED,
    "dataset": {"source": "OpenML", "name": "adult", "version": 2, "openml_id": 1590},
    "split": {"test_size": 0.30, "stratify": TARGET, "random_state": SEED, "before_cleaning": True},
    "missing_token": MISSING_TOKEN,
    "imputation": {"numeric": "median", "categorical": "most_frequent (mode)", "fit_on": "train"},
    "outliers": {"method": "clip", "lower_percentile": 1, "upper_percentile": 99, "fit_on": "train"},
    "duplicates": {"drop_exact_duplicates_from": "train only", "test": "untouched"},
    "encoding": {"numeric": "StandardScaler", "categorical": "OneHotEncoder(handle_unknown=ignore)"},
    "derived_features": {"capital_net": "capital-gain - capital-loss",
                         "hours_per_age": "hours-per-week / (age - 16)"},
    "model": {"name": "LogisticRegression", "max_iter": 1000, "random_state": SEED},
    "positive_label": ">50K",
}


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(obj, name):
    with open(RESULTS / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


# 1. Ingestion -----------------------------------------------------------------
def ingest():
    raw_path = RAW_DIR / "adult_openml_v2.csv"
    if not raw_path.exists():
        bunch = fetch_openml(name="adult", version=2, as_frame=True,
                             parser="auto")
        # The raw copy is written exactly as delivered (target column still called 'class').
        bunch.frame.to_csv(raw_path, index=False)
    raw = pd.read_csv(raw_path, keep_default_na=False, na_values=[""], dtype=str)
    log = {"raw_file": str(raw_path.relative_to(REPO).as_posix()), "raw_sha256": sha256_file(raw_path),
           "rows": int(raw.shape[0]), "columns": int(raw.shape[1]), "column_names": list(raw.columns),
           "expected_rows": 48842, "expected_columns": 15,
           "shape_ok": raw.shape == (48842, 15)}
    print(f"[ingest] rows={log['rows']} columns={log['columns']} (expected 48842 x 15): {log['shape_ok']}")
    write_json(log, "ingestion_log.json")
    return raw, log


def to_schema(raw):
    """Typed working copy. Values are never changed except: target column renamed to
    'income', and empty cells (OpenML's encoding of the original '?') shown as '?'."""
    df = raw.rename(columns={"class": TARGET}).copy()
    for c in CATEGORY_COLUMNS:
        df[c] = df[c].fillna(MISSING_TOKEN).str.strip().astype("category")
    for c in INT_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# 2. Validation ----------------------------------------------------------------
def validate(raw, df):
    report = {"n_rows": int(len(df)), "types": {}, "ranges": {}, "missing": {},
              "unknown_categories": {}, "duplicates": {}}
    for c in INT_COLUMNS:
        values = pd.to_numeric(raw[c], errors="coerce")
        non_numeric = int(values.isna().sum() - raw[c].isna().sum())
        non_integer = int(((values.dropna() % 1) != 0).sum())
        report["types"][c] = {"expected": "int", "non_numeric": non_numeric,
                              "non_integer": non_integer, "ok": non_numeric == 0 and non_integer == 0}
    for c in CATEGORY_COLUMNS:
        report["types"][c] = {"expected": "category", "n_levels": int(df[c].nunique()), "ok": True}
    for c, (lo, hi) in RANGES.items():
        bad = df[(df[c] < lo) | (df[c] > hi)]
        report["ranges"][c] = {"min_allowed": lo, "max_allowed": hi,
                               "observed_min": float(df[c].min()), "observed_max": float(df[c].max()),
                               "violations": int(len(bad)), "example_rows": bad.index[:10].tolist()}
    for c in df.columns:
        n_missing = int((df[c].astype(str) == MISSING_TOKEN).sum() + df[c].isna().sum())
        report["missing"][c] = {"count": n_missing, "percent": round(100 * n_missing / len(df), 3)}
    for c, allowed in ALLOWED.items():
        unknown = sorted(set(df[c].astype(str)) - set(allowed) - {MISSING_TOKEN})
        report["unknown_categories"][c] = unknown
    dup_mask = df.duplicated(keep="first")
    report["duplicates"] = {"exact_duplicate_rows": int(dup_mask.sum()),
                            "policy": "reported only; dropped later from the train split only"}
    report["label_distribution"] = df[TARGET].value_counts().astype(int).to_dict()
    report["all_checks_passed"] = (
        all(t["ok"] for t in report["types"].values())
        and all(r["violations"] == 0 for r in report["ranges"].values())
        and all(len(u) == 0 for u in report["unknown_categories"].values())
    )
    write_json(report, "validation_report.json")

    lines = ["# Validation report", "", f"Rows checked: {len(df)}", "",
             "| check | column | result |", "|---|---|---|"]
    for c, t in report["types"].items():
        detail = (f"non-numeric={t['non_numeric']}, non-integer={t['non_integer']}"
                  if t["expected"] == "int" else f"{t['n_levels']} levels")
        lines.append(f"| type {t['expected']} | {c} | {'OK' if t['ok'] else 'VIOLATION'} ({detail}) |")
    for c, r in report["ranges"].items():
        lines.append(f"| range {r['min_allowed']}-{r['max_allowed']} | {c} | observed "
                     f"{r['observed_min']:g}-{r['observed_max']:g}, violations={r['violations']} |")
    for c, m in report["missing"].items():
        if m["count"]:
            lines.append(f"| missing ('?') | {c} | {m['count']} rows ({m['percent']}%) |")
    for c, u in report["unknown_categories"].items():
        lines.append(f"| allowed categories | {c} | {'OK' if not u else 'unknown: ' + ', '.join(u)} |")
    lines.append(f"| exact duplicates | all columns | {report['duplicates']['exact_duplicate_rows']} rows |")
    (RESULTS / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[validate] all checks passed: {report['all_checks_passed']}; "
          f"missing: { {c: m['count'] for c, m in report['missing'].items() if m['count']} }; "
          f"duplicates: {report['duplicates']['exact_duplicate_rows']}")
    return report


# 3-5. Split, clean, transform, features ----------------------------------------
def build_preprocessor(with_features):
    num_cols = [c for c in INT_COLUMNS]
    if with_features:
        num_cols += ["capital_net", "hours_per_age"]
    cat_cols = [c for c in CATEGORY_COLUMNS if c != TARGET]
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clip", PercentileClipper(1, 99)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("missing", QuestionMarkToNaN()),
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([("num", numeric, num_cols), ("cat", categorical, cat_cols)])
    steps = ([("derive", DerivedFeatures())] if with_features else []) + [("columns", columns)]
    return Pipeline(steps)


def split_and_clean(df):
    X, y = df[FEATURES], (df[TARGET].astype(str) == ">50K").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED)
    train = pd.concat([X_train, y_train.rename(TARGET)], axis=1)
    dup = train.duplicated(keep="first")
    train = train[~dup]
    info = {"train_rows_before_dedup": int(len(X_train)), "train_duplicates_dropped": int(dup.sum()),
            "train_rows": int(len(train)), "test_rows": int(len(X_test)),
            "train_positive_rate": round(float(train[TARGET].mean()), 4),
            "test_positive_rate": round(float(y_test.mean()), 4)}
    print(f"[split/clean] {info}")
    return train[FEATURES], train[TARGET], X_test, y_test, info


def evaluate_features(X_train, y_train, X_test, y_test):
    rows, fitted = [], {}
    for with_features in (False, True):
        pre = build_preprocessor(with_features).fit(X_train, y_train)
        clf = LogisticRegression(max_iter=1000, random_state=SEED)
        clf.fit(pre.transform(X_train), y_train)
        pred = clf.predict(pre.transform(X_test))
        rows.append({"derived_features": with_features,
                     "n_model_inputs": int(pre.transform(X_test.iloc[:1]).shape[1]),
                     "accuracy": round(float(accuracy_score(y_test, pred)), 4),
                     "f1": round(float(f1_score(y_test, pred)), 4)})
        fitted[with_features] = pre
        print(f"[features] derived={with_features}: acc={rows[-1]['accuracy']} f1={rows[-1]['f1']}")
    pd.DataFrame(rows).to_csv(RESULTS / "feature_ablation.csv", index=False)
    return rows, fitted[True]


# 6. Label quality ---------------------------------------------------------------
def label_quality(df):
    feats = df[FEATURES].astype(str)
    grouped = pd.concat([feats, df[TARGET].astype(str)], axis=1).groupby(FEATURES, observed=True)[TARGET]
    n_labels = grouped.nunique()
    conflict_keys = n_labels[n_labels > 1]
    key_index = feats.set_index(FEATURES).index
    conflict_rows = int(key_index.isin(conflict_keys.index).sum())
    dup_feature_groups = int((grouped.size() > 1).sum())

    sample = df.sample(n=50, random_state=SEED).copy()
    flags = []
    for _, r in sample.iterrows():
        f = []
        for c, (lo, hi) in RANGES.items():
            if not lo <= r[c] <= hi:
                f.append(f"{c} out of range")
        if str(r["education"]) in EDUCATION_NUM and EDUCATION_NUM[str(r["education"])] != r["education-num"]:
            f.append("education-num does not match education")
        if r["relationship"] == "Husband" and r["sex"] != "Male":
            f.append("Husband but not Male")
        if r["relationship"] == "Wife" and r["sex"] != "Female":
            f.append("Wife but not Female")
        if r["relationship"] in ("Husband", "Wife") and not str(r["marital-status"]).startswith("Married"):
            f.append("spouse relationship but not married")
        if r["workclass"] == "Never-worked" and r["hours-per-week"] > 0 and r["occupation"] != MISSING_TOKEN:
            f.append("Never-worked but has occupation")
        if r["capital-gain"] == 99999:
            f.append("capital-gain=99999 (top-code sentinel, suspicious)")
        if r["age"] - 5 < r["education-num"]:
            f.append("too young for education level")
        if any(str(r[c]) not in ALLOWED[c] + [MISSING_TOKEN] for c in ALLOWED):
            f.append("category not in data dictionary")
        flags.append("; ".join(f))
    sample["audit_flags"] = flags
    sample.to_csv(RESULTS / "label_audit_50_rows.csv", index_label="row_id")
    result = {
        "duplicate_feature_groups": dup_feature_groups,
        "conflicting_label_groups": int(len(conflict_keys)),
        "rows_in_conflicting_groups": conflict_rows,
        "sample_rows_checked": 50,
        "sample_rows_flagged": int(sum(bool(f) for f in flags)),
        "sample_flags": [f for f in flags if f],
        "sample_rows_with_missing": int((sample[FEATURES].astype(str) == MISSING_TOKEN).any(axis=1).sum()),
    }
    write_json(result, "label_quality.json")
    print(f"[label QA] {result}")
    return result


# 7. Processed data, hash, config ----------------------------------------------------
def save_processed(pre, X_train, y_train, X_test, y_test):
    names = list(pre.get_feature_names_out())
    train = pd.DataFrame(pre.transform(X_train), columns=names).assign(**{TARGET: y_train.to_numpy()})
    test = pd.DataFrame(pre.transform(X_test), columns=names).assign(**{TARGET: y_test.to_numpy()})
    train.insert(0, "split", "train")
    test.insert(0, "split", "test")
    processed = pd.concat([train, test], ignore_index=True)
    path = PROCESSED_DIR / "adult_processed.csv"
    # Fixed float format + LF line endings -> byte-identical file on every run.
    processed.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
    digest = sha256_file(path)
    print(f"[hash] {path.relative_to(REPO).as_posix()} shape={processed.shape} sha256={digest}")
    return {"file": str(path.relative_to(REPO).as_posix()), "rows": int(processed.shape[0]),
            "columns": int(processed.shape[1]), "sha256": digest}


def main():
    set_seeds()
    print_versions.main()
    raw, ingest_log = ingest()
    df = to_schema(raw)
    validation = validate(raw, df)
    X_train, y_train, X_test, y_test, split_info = split_and_clean(df)
    ablation, pre = evaluate_features(X_train, y_train, X_test, y_test)
    joblib.dump(pre, RESULTS / "preprocessor.joblib")
    labels = label_quality(df)
    processed = save_processed(pre, X_train, y_train, X_test, y_test)

    config = dict(CONFIG)
    config["outputs"] = {
        "raw_sha256": ingest_log["raw_sha256"],
        "raw_shape": [ingest_log["rows"], ingest_log["columns"]],
        "validation_all_checks_passed": validation["all_checks_passed"],
        "split": split_info,
        "processed": processed,
        "feature_ablation": ablation,
        "label_quality": {k: v for k, v in labels.items() if k != "sample_flags"},
        "preprocessor": "lab04/results/preprocessor.joblib",
    }
    with open(RESULTS / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    print("[done] config written to lab04/results/config.yaml")


if __name__ == "__main__":
    main()
