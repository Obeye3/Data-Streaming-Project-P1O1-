# INSECTS drift experiment

This package covers Person C’s data preparation and the Figure 7 reproduction for *Online Isolation Forest* by Leveni et al. It includes the prepared streams, the scores from 30 new fits, the local ROC AUC curves, and the released reference curves.

## Data

The authors’ filtered INSECTS CSV has **212,514 samples** and **11,701 anomalies** (5.51%). `x0` through `x9` are the ten features taken by the released experiment script. The other configuration uses `x0` through `x32`, as described in the paper. Both configurations preserve the original row order, features, labels, and zero-based sample IDs. The five drift positions supplied by the authors are **51,255**, **74,381**, **100,944**, **142,291**, and **152,207**. The download script verifies the exact source’s SHA-256 checksum. [Dataset source and experiment code](https://github.com/ineveLoppiliF/Online-Isolation-Forest/tree/e528c86b77219791d026d732f618efb0c7bde3c1)

The synthetic stream contains **30,000 observations**, with 1,651 anomalies from a Bernoulli process with probability 0.055 and seed 42. Before the drift, normal and anomalous points are drawn from two-dimensional Gaussians with identity covariance and means `(0, 0)` and `(0, 4)`. From sample ID `15000` onward, both means shift by `(4, 1.5)`. The `regime` column marks the two phases. This stream is prepared for the later extension.

## Experiment and comparison

I ran oIFOR, asdIFOR, HST, RRCF, and LODA with seeds 42, 43, and 44 for each configuration. The models learn each batch and then score it, reproducing the released benchmark’s batch order and sizes. Anomaly labels enter the evaluation only. I kept the released model settings for both feature counts so the comparison isolates the feature columns. For oIFOR, these settings use 32 trees, a 2,048-sample memory window, and a leaf split parameter of 32. The released code’s steady-state depth limit is 3. The paper’s formula gives 6 for those same values. [Paper](https://proceedings.mlr.press/v235/leveni24a.html) · [Benchmark script](https://github.com/ineveLoppiliF/Online-Isolation-Forest/blob/e528c86b77219791d026d732f618efb0c7bde3c1/experiments/scripts/test/test_kqt_datasets.py)

Each local ROC AUC uses exactly 5,000 samples in the centered half-open interval `[center − 2500, center + 2500)`. The curve evaluates a center every ten samples and takes the median AUC across the three seeds. The right-hand panel uses the authors’ plotting order, which computes AUC after taking the median anomaly score at each sample. Its x-axis uses the exact window centers. Section 5.3 of the paper reports 30 executions per method. The released score archive contains 30 oIFOR executions and 25 for each baseline. For the numerical comparison below, I computed AUC first for both the new and archived runs, then took the run median at each center. [Released plotting script](https://github.com/ineveLoppiliF/Online-Isolation-Forest/blob/e528c86b77219791d026d732f618efb0c7bde3c1/experiments/scripts/plot/plot_results_sliding_window.py)

| oIFOR result | 10 features | 33 features |
|---|---:|---:|
| Median of local ROC AUC across window centers | 0.849 | 0.766 |
| Median whole-stream ROC AUC across seeds | 0.793 | 0.695 |
| Mean absolute difference from the released median local AUC curve | 0.018 | 0.059 |

The 10-feature oIFOR curve is closer to the released reference on this stream. In the nearest nonoverlapping 5,000-sample windows on either side of the first change, its median local ROC AUC falls from **0.903** to **0.753**. The corresponding values for 33 features are **0.834** and **0.700**. The archive omits the feature count, so the feature configuration behind the published curve remains uncertain.

### Implementation details that affect interpretation

- The experiment uses the vendored oIFOR source and the released asdIFOR configuration. HST uses the full stream’s feature bounds, as in the released script. That gives HST access to feature ranges from later in the stream.
- The HST and RRCF array implementations accelerate benchmarking. The verification script checks their scores against PySAD and `rrcf` on both feature sets, including duplicate points and window rollover. Each fit gets an independent seed. I omitted the benchmark’s auxiliary random holdout evaluations, which also change RRCF’s random state in the original script.
- The pinned PySAD 0.2.0 LODA iteratively zeros its own projection coefficients until all are zero. Every run reached this state before the first scored batch and returned tied scores throughout, yielding ROC AUC **0.500**. The archived LODA curve varies. This is a difference between the pinned implementation and the released result.
- The measured runtimes include per-process setup such as JIT compilation and come from concurrent runs. They can be used to track this run but should be kept separate from the paper’s timing comparison.

## Files

| Path | Contents |
|---|---|
| `data/insects_10_features.csv.gz`, `data/insects_33_features.csv.gz` | Prepared INSECTS, with `id`, the feature columns, and `y` (`1` for anomaly). |
| `data/synthetic_drift.csv.gz` | Synthetic observations, labels, and regimes. |
| `data/drift_points.csv`, `data/data_manifest.json` | Change positions, data provenance, and validation details. |
| `results/insects_figure7_reproduction.png`, `.pdf` | The three-panel Figure 7 comparison. |
| `results/insects_run_summary.csv` | One row per fit and the whole-stream AUC, median local AUC, and runtime. |
| `results/insects_median_local_auc.csv.gz` | Median, minimum, and maximum AUC across the three runs at each center, plus AUC of median scores. |
| `results/insects_local_auc_by_run.csv.gz` | All local AUC values for each individual run. |
| `results/insects_scores.csv.gz` | All 30 score vectors aligned to the original sample IDs and labels. |
| `results/insects_released_reference.csv.gz`, `results/insects_reference_comparison.csv` | Curves derived from the authors’ score archive and numerical comparisons. |
| `prepare_data.py`, `run_experiment.py`, `summarize_results.py` | Download and preparation, benchmarking, and exports. |

## Run again

Tested with Python 3.12.16. Use a fresh virtual environment. Install PySAD 0.2.0 without its historical dependency pins because they predate Python 3.12. The requirements file pins the compatible versions used here, including NumPy 2.3.5, SciPy 1.17.0, and PyOD 2.0.1.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps pysad==0.2.0
python verify_reproduction.py
python run_experiment.py --workers 4
python summarize_results.py
```

Use `python prepare_data.py` to regenerate the bundled data from the pinned INSECTS download and synthetic seed. The summary script reuses the reference CSV in `results`. On a fresh checkout without that CSV, pass `--download-reference` to rebuild it from the 313 MB archived scores. The prepared data and the score tables use gzip compression and can be read directly with `pandas.read_csv`.

## Sources and credit

- Leveni, F., Weigert Cassales, G., Pfahringer, B., Bifet, A., and Boracchi, G. (2024). *Online Isolation Forest*. ICML, PMLR 235, 27288–27298. [Paper](https://proceedings.mlr.press/v235/leveni24a.html)
- The vendored model is from revision `e528c86b77219791d026d732f618efb0c7bde3c1`. Its MIT license is included in `vendor/LICENSE_OnlineIForest`. [Authors’ repository](https://github.com/ineveLoppiliF/Online-Isolation-Forest/tree/e528c86b77219791d026d732f618efb0c7bde3c1)
- Souza, V. M. A., Reis, D. M. D., Maletzke, A. G., and Batista, G. E. A. P. A. (2020). *Challenges in Benchmarking Stream Learning Algorithms with Real-world Data*. INSECTS is distributed by the USP Data Stream Repository under CC BY 4.0. The enclosed INSECTS files are derived from the filtered CSV released by Leveni et al. [Dataset repository](https://sites.google.com/view/uspdsrepository) · [Paper](https://doi.org/10.1007/s10618-020-00698-5)
