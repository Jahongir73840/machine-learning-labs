# Lab 4: Data pipeline and quality

Reading: Reddi Ch. 5 §§5.2–5.5, Ch. 6 §§6.2–6.8.

## 1. Goal

Build a reproducible, leakage-free data pipeline for the UCI Adult dataset:
ingestion, schema validation, cleaning and transformation fitted on training
data only, derived features, a label-quality audit, a hash of the processed
data and a data card — all runnable with one command.

### Problem definition

**Task.** Predict whether a person's annual income exceeds $50,000 from 1994
US census attributes. This is binary classification.

**Inputs.** The 14 features of Adult: age, workclass, fnlwgt, education,
education-num, marital-status, occupation, relationship, race, sex,
capital-gain, capital-loss, hours-per-week, native-country (6 integer, 8
categorical). **Output.** `income` ∈ {`<=50K`, `>50K`}; `>50K` is the
positive class.

**Success metrics.** F1 of the positive class (primary, because only 24% of
people are positive, so accuracy alone rewards predicting `<=50K`) and accuracy
(secondary, for comparability with the literature). Baseline: logistic
regression.

**Constraints.** (1) No leakage: the test set is split off before any
cleaning and nothing — imputation values, clipping thresholds, scaling,
category vocabularies, duplicate removal — is learned from it. (2) Reproducible:
fixed seed 42, the raw file is never modified, the processed data is hashed and
the full configuration is stored with it; the whole pipeline runs with one
command. (3) Validation reports problems instead of silently dropping rows.
(4) Sensitive attributes (race, sex) are present; results must not be used for
decisions about individuals.

## 2. Method

One command: `python lab04/src/pipeline.py` (code in `src/pipeline.py`,
schema in `src/schema.py`, custom transformers in `src/transforms.py`).

1. **Ingestion.** `fetch_openml(name='adult', version=2, as_frame=True)`;
   the frame is written once to `data/raw/adult_openml_v2.csv` and never
   modified. Row/column count and the raw SHA256 are logged.
2. **Validation** against the schema from the manual (types, ranges: age 17–90,
   hours 1–99, capital-gain 0–99,999, capital-loss 0–4,356; `?` = missing and
   allowed) plus the allowed category lists from the data dictionary
   (`adult.names`) and an exact-duplicate count. OpenML stores the original `?`
   as empty cells; they are mapped back to `?`. No row is removed here.
3. **Split** 70/30 stratified on income, `random_state=42`, *before* cleaning.
4. **Cleaning/transformation** (an sklearn `Pipeline` fitted on train only):
   drop exact duplicates from train (test untouched) → derived features →
   numeric: median imputation → clip to the train 1st/99th percentile →
   standard scaling; categorical: `?`→NaN → mode imputation → one-hot
   (`handle_unknown='ignore'`). Saved with `joblib.dump` to
   [`results/preprocessor.joblib`](results/preprocessor.joblib).
5. **Derived features:** `capital_net = capital-gain − capital-loss`,
   `hours_per_age = hours-per-week / (age − 16)` (age ≥ 17, so no division by
   0). Both are per-row formulas without fitted state, so they cannot leak.
   Evaluated with `LogisticRegression(max_iter=1000, random_state=42)` with and
   without them.
6. **Label quality.** Duplicate-conflict audit: group rows by all 14 features
   and count groups with more than one income label. 50 random rows
   (`random_state=42`) re-checked against the data dictionary: ranges,
   education ↔ education-num, Husband ↔ Male, Wife ↔ Female, spouse ↔ married,
   Never-worked ↔ occupation, age vs. years of education, unknown categories,
   capital-gain = 99,999 sentinel. Rules are scripted; the 50 rows with their
   flags are in [`results/label_audit_50_rows.csv`](results/label_audit_50_rows.csv)
   for manual review.
7. **Hash and config.** Processed train + test written as CSV with a fixed
   float format and line endings, SHA256 computed and stored together with
   every pipeline parameter in [`results/config.yaml`](results/config.yaml).

## 3. Results

### Ingestion ([`results/ingestion_log.json`](results/ingestion_log.json))

48,842 rows × 15 columns — matches the expected count.

### Validation ([`results/validation_report.md`](results/validation_report.md))

| Check | Result |
|---|---|
| Types (6 int, 9 category) | all OK — no non-numeric or non-integer values |
| Ranges | 0 violations; observed age 17–90, hours 1–99, capital-gain 0–99,999, capital-loss 0–4,356 |
| Allowed categories | all values in the data dictionary |
| Missing (`?`) | workclass 2,799 (5.73%), occupation 2,809 (5.75%), native-country 857 (1.75%) |
| Exact duplicate rows | 52 (reported, not dropped) |
| Label distribution | `<=50K` 37,155 / `>50K` 11,687 |

Observed min/max equal the allowed bounds exactly — the manual's ranges are the
dataset's own caps (age 90, hours 99, capital-gain 99,999 are top-codes).

### Split and cleaning

| | Rows | Positive rate |
|---|---|---|
| Train before dedup | 34,189 | |
| Duplicates dropped (train only) | 24 | |
| Train after cleaning | 34,165 | 0.2394 |
| Test (untouched) | 14,653 | 0.2393 |

### Derived features ([`results/feature_ablation.csv`](results/feature_ablation.csv))

| Features | Model inputs | Accuracy | F1 (>50K) |
|---|---|---|---|
| Base 14 features | 105 | 0.8540 | 0.6601 |
| + capital_net, hours_per_age | 107 | **0.8578** | **0.6696** |

### Label quality ([`results/label_quality.json`](results/label_quality.json))

| Audit | Result |
|---|---|
| Groups of identical feature rows | 54 |
| …of which with **conflicting income labels** | **5 groups (10 rows)** |
| 50 random rows checked against data dictionary | 0 impossible values flagged; 3 rows contain `?` |

### Reproducibility

Processed dataset: 48,818 rows × 109 columns, SHA256
`029cac657ba8a7b44f3c6c58047c2e445e0bfd663a622cff9c81bbdc159f95ad` — identical
across repeated runs of the pipeline. Raw SHA256
`d273d956c28eba72241f69dcbb78e37e93862248503a1873fb44b9fc2a6ae00b`.
Data card: [`data_card.md`](data_card.md).

## 4. Conclusions

1. **Passing validation does not mean the data is clean.** Every schema check
   passed, yet the data has 7.4% of rows with missing values, 52 duplicates and
   10 rows whose identical features carry opposite labels. The ranges passed
   only because their bounds coincide with the dataset's top-codes (e.g.
   capital-gain = 99,999 in 244 rows is a cap, not a real amount). Validation
   rules must come from the domain, not from the data's own min/max.
2. **Leakage prevention is mostly about order.** Splitting first and fitting the
   imputer, clipping percentiles, scaler and one-hot vocabulary inside one
   pipeline on the training rows means the test set influences nothing.
   Deduplicating only train (24 rows) keeps the test distribution as it would be
   in production; the positive rate stayed 0.239 in both splits.
3. **Cheap features help a little, label noise caps the rest.** The two derived
   features raised F1 by about 0.01 (0.660 → 0.670) and accuracy by 0.4 points.
   The gain is small because a linear model already sees each input separately,
   and `capital_net` mainly combines two sparse columns. The duplicate-conflict
   audit shows that some rows are impossible to classify correctly from these 14
   features at all, so no model can reach 100%.
