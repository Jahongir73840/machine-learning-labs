# Validation report

Rows checked: 48842

| check | column | result |
|---|---|---|
| type int | age | OK (non-numeric=0, non-integer=0) |
| type int | fnlwgt | OK (non-numeric=0, non-integer=0) |
| type int | education-num | OK (non-numeric=0, non-integer=0) |
| type int | capital-gain | OK (non-numeric=0, non-integer=0) |
| type int | capital-loss | OK (non-numeric=0, non-integer=0) |
| type int | hours-per-week | OK (non-numeric=0, non-integer=0) |
| type category | workclass | OK (9 levels) |
| type category | education | OK (16 levels) |
| type category | marital-status | OK (7 levels) |
| type category | occupation | OK (15 levels) |
| type category | relationship | OK (6 levels) |
| type category | race | OK (5 levels) |
| type category | sex | OK (2 levels) |
| type category | native-country | OK (42 levels) |
| type category | income | OK (2 levels) |
| range 17-90 | age | observed 17-90, violations=0 |
| range 1-99 | hours-per-week | observed 1-99, violations=0 |
| range 0-99999 | capital-gain | observed 0-99999, violations=0 |
| range 0-4356 | capital-loss | observed 0-4356, violations=0 |
| missing ('?') | workclass | 2799 rows (5.731%) |
| missing ('?') | occupation | 2809 rows (5.751%) |
| missing ('?') | native-country | 857 rows (1.755%) |
| allowed categories | workclass | OK |
| allowed categories | education | OK |
| allowed categories | marital-status | OK |
| allowed categories | occupation | OK |
| allowed categories | relationship | OK |
| allowed categories | race | OK |
| allowed categories | sex | OK |
| allowed categories | native-country | OK |
| allowed categories | income | OK |
| exact duplicates | all columns | 52 rows |
