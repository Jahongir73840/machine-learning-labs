# ML Systems Labs

Laboratory work for *Introduction to Machine Learning Systems* (V. J. Reddi).
Each lab lives in its own folder with `report.md`, `src/`, `results/` and a
`screens/` folder for screenshots.

| Lab | Topic | Dataset | Run |
|---|---|---|---|
| [lab01](lab01/report.md) | Environment and first system measurements | Breast Cancer Wisconsin | `python lab01/src/run_all.py` |
| [lab02](lab02/report.md) | A neural network from scratch (NumPy) | sklearn digits | `python lab02/src/run_all.py` |
| [lab03](lab03/report.md) | Architectures and their costs (MLP / CNN / Attention) | Fashion-MNIST | `python lab03/src/run_all.py` |
| [lab04](lab04/report.md) | Data pipeline and quality | UCI Adult (OpenML 1590) | `python lab04/src/pipeline.py` |
| [lab05](lab05/report.md) | Frameworks and automatic differentiation | make_moons, synthetic | `python lab05/src/run_all.py` |
| [lab06](lab06/report.md) | Training pipelines (YAML, MLflow, profiler) + [project proposal](lab06/proposal.md) | Fashion-MNIST | `python lab06/src/run_all.py` |
| [lab07](lab07/report.md) | Compression: pruning and distillation | Fashion-MNIST | `python lab07/src/run_all.py` |
| [lab08](lab08/report.md) | Quantization, ONNX export + project milestone | Fashion-MNIST, UCI Adult | `python lab08/src/run_all.py` (after lab07) |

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
lab05/  report.md  src/  results/  screens/
lab06/  report.md  proposal.md  src/ (config.yaml)  results/  screens/
lab07/  report.md  src/  results/ (models/)  screens/
lab08/  report.md  src/  results/ (project/)  screens/
```

Lab 6 logs every run to MLflow in `lab06/mlruns/` (ignored by Git; the runs are
exported to `lab06/results/mlflow_runs.csv`). View them with
`mlflow ui --backend-store-uri lab06/mlruns`. Lab 8 loads the models trained in
Lab 7 and re-uses the Lab 4 pipeline for the individual project.
