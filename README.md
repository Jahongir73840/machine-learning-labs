# ML Systems Labs

Laboratory work for *Introduction to Machine Learning Systems* (V. J. Reddi).
Each lab lives in its own folder with `report.md`, `src/`, `results/` and an
(empty) `screens/` folder for screenshots.

| Lab | Topic | Dataset | Run |
|---|---|---|---|
| [lab01](lab01/report.md) | Environment and first system measurements | Breast Cancer Wisconsin | `python lab01/src/run_all.py` |
| [lab02](lab02/report.md) | A neural network from scratch (NumPy) | sklearn digits | `python lab02/src/run_all.py` |
| [lab03](lab03/report.md) | Architectures and their costs (MLP / CNN / Attention) | Fashion-MNIST | `python lab03/src/run_all.py` |
| [lab04](lab04/report.md) | Data pipeline and quality | UCI Adult (OpenML 1590) | `python lab04/src/pipeline.py` |

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Every lab starts by running its `src/print_versions.py`, which writes
`results/versions.txt`.

Datasets are downloaded on first run into `data/` at the repository root
(ignored by Git).

## Deviation from the manual's pinned versions

The manual pins `pyarrow==16.1.0` together with `mlflow==2.14.1`, but
`mlflow 2.14.1` declares `pyarrow<16`, so pip cannot resolve the set
(`ResolutionImpossible`). `requirements.txt` therefore pins
`pyarrow==15.0.2`, the newest version that satisfies mlflow. Every other
version is exactly as in the manual.

The labs were run with Python 3.11.9 (the manual asks for 3.11.8; same minor
version, no API differences).

## Layout

```
README.md
requirements.txt
.gitignore
lab01/  report.md  src/  results/  screens/
lab02/  report.md  src/  results/  screens/
lab03/  report.md  src/  results/  screens/
lab04/  report.md  data_card.md  src/  results/  screens/
```
