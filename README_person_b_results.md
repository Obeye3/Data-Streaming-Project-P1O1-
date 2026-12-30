# Stationary result reproduction (Person B)

## What is included

- `results/stationary_reproduction.csv`: all 279 completed unique runs (including 24 unmatched extra runs).
- `results/stationary_actual_protocol.json`: actual completed protocol and seed counts; the original planned protocol remains in the repository for traceability.
- `results/stationary_large_metadata/`: worker logs, source and file hashes, configs and per-run provenance for all five large datasets.
- `notebooks/P1O1_Large_Datasets_Team.ipynb`: successful worker notebook; raw datasets and Drive files are not included.
- `src/analyze_stationary.py`: paired-seed medians, dataset-level Friedman/Nemenyi tests, LODA-excluded sensitivity analysis and plots.
- `results/stationary_reference_paper.csv`: Table 4 reference values, from the ICML 2024 paper.
- `results/stationary_summary.csv`, `stationary_paper_comparison.csv`, `stationary_rank_summary.csv`, `stationary_speedups.csv`, `stationary_nemenyi.csv`, `stationary_statistics.json`: generated outputs.
- `figures/stationary_*.pdf` and `.png`: direct AUC comparison, log-scale runtime, and critical-difference diagrams.
- `report/person_b.md`: experimental setup, interpretation, limitations and contribution draft.

## Regenerate summary and figures

From the repository root, with the pinned Python environment installed:

```bash
python -m src.analyze_stationary
```

This works directly from the CSVs and does not rerun any long benchmarks or need the raw datasets. Median calculations use only seeds shared by all methods within each dataset; extra completed runs remain in the raw file. Four datasets have 10 matched seeds, two have 3, five have 1. The input file contains 279 runs; the paired analysis uses 255. Single-seed standard deviations are missing rather than zero.

## Clean environment smoke checks (Python 3.10)

Run from the root of a clean clone in a fresh virtual environment:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.run --method oifor --dataset toy --seeds 0 --out /tmp/p1o1_smoke.csv
python -m src.analyze_stationary --out /tmp/p1o1_analysis --figures /tmp/p1o1_figures
```

On Windows, replace `/tmp/...` paths with local temporary paths. These checks are separate from the full, time-consuming reproduction. The analysis can also be regenerated using the Docker image after validating the Docker build. See `README_person_b.md` for baseline documentation and Docker commands.

## Limitations

The five large datasets have only one seed due to compute cost. LODA returns ROC-AUC 0.5 for every stationary run; we report it as observed, and include sensitivity analysis without it. Runtime comparisons are descriptive given different hardware and concurrency. Annthyroid and HTTP public dataset dimensions differ slightly from the paper. HST's full-stream feature bounds are not causal calibration. See `report/person_b.md` for further detail and the interpretation of statistical results.

## Automated Docker verification

The GitHub Actions workflow `.github/workflows/reproducibility.yml` builds the existing Python 3.10 Dockerfile, runs the test suite, executes a short generated-toy-data smoke test, regenerates the stationary analysis from the committed results, and compares the five generated tables to the committed tables with numerical tolerance. It checks the raw/matched run counts and all eight figures. It does not need the real datasets or Colab Pro. Once pushed to GitHub, check the **Actions** tab for the `Reproducibility and Docker smoke tests` workflow. A green run confirms these smoke checks, not a new execution of the full 279-run benchmark.

To reproduce the Docker verification locally when Docker is available:

```bash
docker build -t p1o1-ci .
docker run --rm p1o1-ci
docker run --rm p1o1-ci python -m src.run --method oifor --dataset toy --seeds 0 --out /tmp/p1o1_smoke.csv
docker run --rm p1o1-ci python -m src.analyze_stationary --out /tmp/p1o1_analysis --figures /tmp/p1o1_figures
```

The committed stationary analysis was independently regenerated from a fresh `git archive` of commit `45a0da9` on Windows: all five numerical output tables agreed with their committed counterparts (relative tolerance 1e-6, absolute tolerance 1e-8), and all eight figures were recreated. That check used the available Python 3.15 environment because the pinned Python 3.10 packages could not be downloaded in the restricted session. The Docker and pinned-dependency tests require a successful GitHub Actions run; do not describe them as passed until the workflow finishes successfully.
