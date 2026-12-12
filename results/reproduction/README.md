# Standalone reproduction check

The command `python run_experiments.py --data data/student-por.csv --output runs/reproduction` completed with exit code 0 in the assistant's local CPU environment. E1–E5: all 13 archived CSV tables matched numerically to tolerance 1e-12, with fit/score timing columns excluded; text fields also matched. The dataset SHA-256 matched. PNG pixels and elapsed times were not compared. E6 was first run in this environment and its outputs are in `../supplementary_results/`.

Original Colab: Python 3.13.18, pandas 2.2.3, NumPy 2.4.6, scikit-learn 1.6.1, Matplotlib 3.10.0. Reproduction: Python 3.13.5, pandas 2.2.3, NumPy 2.3.5, scikit-learn 1.8.0, Matplotlib 3.10.8. The run was not a second Colab run. See `run_metadata.json`. Matplotlib issued harmless non-interactive display warnings; the run completed.
