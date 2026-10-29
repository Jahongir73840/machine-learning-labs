# Data card: UCI Adult (Census Income)

## Source

- **Dataset:** Adult / Census Income, extracted by Barry Becker from the 1994
  US Census database (Kohavi & Becker, 1996).
- **Original host:** UCI Machine Learning Repository,
  https://archive.ics.uci.edu/dataset/2/adult
- **Copy used:** OpenML dataset 1590 (`name='adult', version=2`), loaded with
  `sklearn.datasets.fetch_openml(name='adult', version=2, as_frame=True)`.
  OpenML merges the original `adult.data` and `adult.test` files.
- **Raw file in this repo:** `data/raw/adult_openml_v2.csv` (written once,
  never modified; not committed), SHA256
  `d273d956c28eba72241f69dcbb78e37e93862248503a1873fb44b9fc2a6ae00b`.

## License

Creative Commons Attribution 4.0 International (CC BY 4.0), as stated by the UCI
repository. Use requires attribution to the original authors.

## Size and structure

| Item | Value |
|---|---|
| Rows | 48,842 |
| Columns | 15 (14 features + target) |
| Numeric features | age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week |
| Categorical features | workclass, education, marital-status, occupation, relationship, race, sex, native-country |
| Target | `income` (`class` in OpenML): `<=50K` 37,155 (76.1%), `>50K` 11,687 (23.9%) |
| Missing values (`?`) | workclass 2,799 · occupation 2,809 · native-country 857 · 3,620 rows (7.4%) have at least one |
| Exact duplicate rows | 52 |
| Duplicate feature rows with conflicting labels | 5 groups / 10 rows |
| Raw CSV size | 5.3 MB |

**Processed dataset** (`data/processed/adult_processed.csv`, produced by
`python lab04/src/pipeline.py`): 48,818 rows (34,165 train after removing 24
duplicates + 14,653 untouched test) × 109 columns (8 scaled numeric incl. 2
derived features, 99 one-hot columns, `split`, `income`), SHA256
`029cac657ba8a7b44f3c6c58047c2e445e0bfd663a622cff9c81bbdc159f95ad`.
The hash is reproduced bit-for-bit by rerunning the pipeline.

## Intended use

Teaching and benchmarking binary classification (income > 50K) and data
pipelines. **Not** suitable for real decisions about individuals (credit,
hiring, housing): the data is 30 years old and income thresholds are not
inflation-adjusted.

## Known biases

- **Sex imbalance:** 66.8% male, 33.2% female. Positive rate differs strongly:
  30.4% of men vs 10.9% of women earn >50K. A model will learn and reproduce
  this gap.
- **Race imbalance:** 85.5% White, 9.6% Black, 3.1% Asian-Pac-Islander, 1.0%
  Amer-Indian-Eskimo, 0.8% Other. Small groups give unreliable per-group
  metrics. Positive rate: White 25.4%, Asian-Pac-Islander 26.9%, Black 12.1%,
  Amer-Indian-Eskimo 11.7%.
- **Geography:** 89.7% of rows are from the United States; 40 other countries
  share the remaining 10%, many with only a few dozen rows.
- **Time:** 1994 census. Occupations, wages and the meaning of the $50K
  threshold have changed since.
- **Censoring / top-coding:** capital-gain is capped at 99,999 (244 rows),
  hours-per-week at 99 (137 rows), age at 90 (55 rows). These are sentinel or
  capped values, not exact measurements.
- **Missingness is not random:** `?` in workclass and occupation appear together
  (people outside the labour force); imputing the mode (Private /
  Prof-specialty) hides that information.
- `fnlwgt` is a census sampling weight, not a personal attribute; using it as a
  feature is questionable.

## Privacy concerns

- The data is de-identified (no names, addresses or IDs), but it contains
  sensitive attributes: race, sex, marital status, native country, income.
- Combinations of rare values (e.g. small native country + occupation + age)
  can make a row close to unique, which is a re-identification risk in principle,
  even if a 1994 census extract is low risk in practice.
- Any model trained on this data uses protected attributes (race, sex)
  directly; for a real system these would need a fairness review (Lab 11).

## Pipeline summary

Ingest (read-only raw copy) → validate (schema types, ranges, missing values,
allowed categories, duplicates — report only) → stratified 70/30 split →
drop exact duplicates in train only → derived features → median/mode imputation
fitted on train → 1st/99th-percentile clipping fitted on train → standard
scaling + one-hot encoding fitted on train → SHA256 + `results/config.yaml`.
Fitted transformer: `lab04/results/preprocessor.joblib`.
