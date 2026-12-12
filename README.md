# AI-Based Student Performance Prediction

MSC 520 Artificial Intelligence | Fahad Bin Sultan University | Fall 2026

Fatima Hassan Al-ghabban (202418016)

## Problem and scope
Predict academic risk (G3 < 10/20) using candidate early predictors in the UCI Portuguese-course dataset. E1 compares a majority baseline, Random Forest and MLP on a held-out test set. E2–E6 use only the development data and were added after E1 test results were examined.

## Setup and run
1. Obtain `student-por.csv` using `data/README.md`. Place it in `data/` locally. Do not commit raw data.
2. Use Python 3.13. Install the original Colab dependencies: `python -m pip install -r requirements.txt`. Alternatively use `requirements-reproduction.txt` for the tested local principal versions.
3. From the repository root, execute `python run_experiments.py --data data/student-por.csv --output runs/reproduction`. Choose a new output directory on each run. The script writes `runs/reproduction/original_results/` and `runs/reproduction/supplementary_results/`, never the archived `results/` directories.
4. The Colab alternative is to upload `notebooks/student_performance.ipynb` and `student-por.csv`, choose CPU and execute in order. The notebook writes session-local `results/` and `supplementary_results/`, then exports both in a separate ZIP.
5. Compare numeric tables with the archived `results/original_results/` and `results/supplementary_results/`. The standalone script completed E1–E6 in a separate CPU environment; 13 archived E1–E5 CSVs matched numerically excluding timing columns. See `results/reproduction/`.

## Main findings
- E1 independent test: RF F1 0.3243, recall 0.30, AUC 0.7225; MLP F1 0.1538; dummy F1 0.
- E2 nested CV: RF F1 0.5386; logistic regression 0.4754 and AUC 0.7794.
- E5 later grades: RF mean nested F1 0.7428, not a test result.
- E6: RF F1 with 9/15/28 predictors was 0.5386/0.4494/0.4919; LR F1 was 0.4754/0.5052/0.4843. Wider RF feature sets improved AUC but not F1. This is exploratory.
- Fairness: recall 0.30 in both recorded sex groups, only 10 positives per group.

## Repository structure
- `notebooks/`: E1–E6 notebook source; transient outputs and student-row previews cleared.
- `run_experiments.py`: standalone E1–E6 implementation.
- `results/`: original Colab aggregate evidence, E6 outputs and reproduction evidence.
- `report/`: technical report PDF and editable Word file.
- `slides/`: presentation PDF and PowerPoint.
- `data/README.md`: provenance, licensing and access instructions.
- `docs/`: defense notes, references and submission checklist.

## Limitations and attribution

The system is intended for academic research rather than real-world deployment.

Generative AI tools assisted with experimental planning, code development, execution of supplementary experiments, result interpretation, literature verification and document preparation. Further details are provided in `AI_ASSISTANCE.md`.

No pretrained models were used. The MIT license applies only to eligible project code. Third-party software, datasets, university marks and publications retain their original terms.
