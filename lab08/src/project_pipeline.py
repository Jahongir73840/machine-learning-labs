"""Individual project, data pipeline (Lab 8 milestone).

Re-uses the Lab 4 leakage-free pipeline for UCI Adult (lab04/src): the same raw
file, schema, split (70/30 stratified, seed 42, BEFORE cleaning), train-only
deduplication and the same preprocessor (median/mode imputation, 1-99 percentile
clipping, scaling, one-hot, derived features capital_net and hours_per_age).
Project addition: a stratified 15% validation split carved out of the cleaned
training rows (for early stopping and threshold tuning), and the preprocessor
is fitted on the remaining 85% only, so neither validation nor test rows
influence any fitted statistic. (One native-country level, Holand-Netherlands,
occurs once in the data and is not in the 85% part, so the one-hot encoder
produces 106 inputs instead of Lab 4's 107; handle_unknown='ignore' covers it.)

    python lab08/src/project_pipeline.py      -> lab08/results/project/data_manifest.json
"""
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

LAB_DIR = Path(__file__).resolve().parents[1]
REPO = LAB_DIR.parent
OUT = LAB_DIR / "results" / "project"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "lab04" / "src"))
import pipeline as lab4  # noqa: E402  (Lab 4 pipeline: to_schema, split_and_clean, build_preprocessor)

SEED = 42
VAL_FRACTION = 0.15


def load_raw():
    raw_path = lab4.RAW_DIR / "adult_openml_v2.csv"
    if not raw_path.exists():
        lab4.ingest()  # downloads from OpenML once and writes the untouched raw copy
    raw = pd.read_csv(raw_path, keep_default_na=False, na_values=[""], dtype=str)
    return raw, lab4.sha256_file(raw_path)


def sha256_array(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()


def build():
    raw, raw_sha = load_raw()
    df = lab4.to_schema(raw)
    X_train_full, y_train_full, X_test, y_test, split_info = lab4.split_and_clean(df)
    X_tr, X_val, y_tr, y_val = train_test_split(X_train_full, y_train_full, test_size=VAL_FRACTION,
                                                stratify=y_train_full, random_state=SEED)
    pre = lab4.build_preprocessor(with_features=True).fit(X_tr, y_tr)
    arrays = {
        "train": (pre.transform(X_tr).astype(np.float32), y_tr.to_numpy()),
        "val": (pre.transform(X_val).astype(np.float32), y_val.to_numpy()),
        "test": (pre.transform(X_test).astype(np.float32), y_test.to_numpy()),
    }
    raw_frames = {"train": X_tr, "val": X_val, "test": X_test}
    return pre, arrays, raw_frames, {"raw_sha256": raw_sha, "lab4_split": split_info}


def main():
    pre, arrays, _, info = build()
    joblib.dump(pre, OUT / "preprocessor.joblib")
    manifest = {
        "source": "UCI Adult, OpenML 1590 (lab04 raw copy data/raw/adult_openml_v2.csv)",
        "pipeline": "lab04/src/pipeline.py (to_schema, split_and_clean, build_preprocessor with derived features)",
        "seed": SEED, "validation_fraction_of_train": VAL_FRACTION, **info,
        "n_features": int(arrays["train"][0].shape[1]),
        "splits": {k: {"rows": int(len(y)), "positive_rate": round(float(y.mean()), 4), "sha256_X": sha256_array(X)}
                   for k, (X, y) in arrays.items()},
        "preprocessor": "lab08/results/project/preprocessor.joblib (fitted on the 85% train part only)",
    }
    (OUT / "data_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest["splits"], indent=1))


if __name__ == "__main__":
    main()
