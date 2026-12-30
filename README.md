# Online Isolation Forest: reproduction and extension

Data Stream Processing — Master 2 Data Science, Institut Polytechnique de Paris (École Polytechnique).

This project reproduces and extends *Online Isolation Forest* (Leveni et al., ICML 2024). We compare five streaming anomaly detectors (oIFOR, asdIFOR, HST, RRCF and LODA), investigate the depth threshold and other hyperparameters, reproduce the INSECTS concept-drift experiment, and evaluate a multi-resolution forest extension.

## Results and documentation

| Study | Results and reproducibility |
|---|---|
| Stationary benchmarks | [Experimental setup and findings](report/person_b.md), [analysis documentation](README_person_b_results.md), [raw runs](results/stationary_reproduction.csv), [paired-seed summary](results/stationary_summary.csv), [paper comparison](results/stationary_paper_comparison.csv), [AUC figure](figures/stationary_auc_comparison.pdf), [runtime figure](figures/stationary_runtime.pdf) |
| Ablation and depth threshold | [Ablation summary](results/ablation_summary.csv), [depth threshold summary](results/depth_threshold_summary.csv), [depth notebook](notebooks/depth.ipynb), [depth threshold figure](figures/depth_threshold.pdf) |
| INSECTS and concept-drift extension | [Experimental setup and findings](report/person_c.md), [data and experiment instructions](README_person_c.md), [INSECTS reproduction](figures/person_c_figure7.pdf), [extension figure](figures/person_c_extension_drift.png) |
| Baseline integration | [Implementation and smoke tests](README_person_b.md) |

Across the eleven stationary datasets, 279 runs were completed; 255 enter the matched-seed comparison. The ordering by mean AUC rank agrees with the paper, and oIFOR has the fastest observed median runtime on all eleven datasets. The reproduction is not an exact replication of the original repetition count: five large datasets have only one seed, runtime environments differ, and LODA produced AUC 0.5 in all stationary runs. The report and analysis discuss these limitations and include a sensitivity analysis excluding LODA.

## Installation and verification

The pinned dependencies were designed for **Python 3.10**. From the repository root on Linux/macOS:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.run --method oifor --dataset toy --seeds 0 --out results/verification/toy.csv
```

On Windows, create the environment with an installed Python 3.10 interpreter (for example `py -3.10 -m venv .venv` if the Python launcher is installed), then activate with `.\.venv\Scripts\Activate.ps1`.

Alternatively, the Docker image provides the pinned environment:

```bash
docker build -t p1o1 .
docker run --rm p1o1
```

[GitHub Actions](https://github.com/Obeye3/Data-Streaming-Project-P1O1-/actions/workflows/reproducibility.yml) runs a Docker build, tests, a generated-toy-data smoke test and verification of the committed stationary analysis. These checks do not rerun the full benchmark.

## Reproducing the experiments

To regenerate stationary tables and figures **from the recorded results**, without datasets or expensive training runs:

```bash
python -m src.analyze_stationary --out results/verification/stationary --figures results/verification/figures
```

For full runs, use `python -m src.prepare_data --all` to prepare datasets from the authors' public files. Raw dataset archives are intentionally not versioned. The public Annthyroid and HTTP files have slightly different row counts from those reported in the paper. We retain the published file contents.

The [small-dataset Colab notebook](notebooks/P1O1_Person_B_Checkpoint_2.ipynb) and [large-dataset worker notebook](notebooks/P1O1_Large_Datasets_Team.ipynb) document the resumable execution. Consult the [actual protocol](results/stationary_actual_protocol.json) for the completed seeds and the [large-dataset metadata](results/stationary_large_metadata/) for sources, hashes, configurations and run provenance. Repeating all runs requires substantial CPU time; the analysis-only verification is the quick alternative. See [INSECTS and extension instructions](README_person_c.md) for the other experiments.

## Repository structure

```text
third_party/   original authors' code and license
src/           data preparation, method wrappers, runners and analysis
tests/         reproducibility and functionality tests
notebooks/     experiment notebooks
data/          local datasets (not committed)
results/       recorded experiment runs, summaries and provenance
figures/       experiment figures
report/        scientific report sections
slides/        presentation sections
```

## Credits

The original Online Isolation Forest implementation in `third_party/` was written by the authors of the paper. Source: https://github.com/ineveLoppiliF/Online-Isolation-Forest (MIT license). The baseline wrappers use PySAD 0.2.0.

> F. Leveni, G. Weigert Cassales, B. Pfahringer, A. Bifet, G. Boracchi. Online Isolation Forest. Proceedings of the 41st International Conference on Machine Learning, PMLR 235:27288–27298, 2024.
