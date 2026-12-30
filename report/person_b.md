# Stationary experiments — Person B

## Experimental setup

We evaluated oIFOR, asdIFOR, Half-Space Trees (HST), Robust Random Cut Forest (RRCF) and LODA on the 11 stationary datasets from the authors' benchmark. The four baseline implementations are accessed through PySAD 0.2.0 adapters; a local asdIFOR constructor patch forwards the underlying Isolation Forest hyperparameters. Dependencies are pinned in `requirements.txt` and the Dockerfile. All runs use the benchmark code at commit `6bbe5e00cca98b901507b384bbc83df005adfa3b` (the stationary experiments use the code-depth oIFOR variant, `paper_depth=False`).

For each dataset and seed, the same shuffled stream is presented to each method, in batches of 100 observations. Each batch updates the model and is then scored; we compute ROC-AUC over the full stream using the labels only for evaluation. Time is elapsed wall-clock time in the learn/score loop (excluding model construction and loading). HST initializes its feature bounds from the complete dataset, following the original code; this is not a strictly causal calibration. The original implementation uses near-equal `array_split` batches, so our fixed-size batching is a minor protocol difference. The principal settings are:

| Method | Configuration |
|---|---|
| oIFOR | 32 trees, window 2,048, max leaf samples 32, code-depth variant |
| asdIFOR | 32 trees, window 2,048, max samples 256 |
| HST | 32 trees, window 250, maximum depth 15 |
| RRCF | 32 trees, tree size 256, shingle size 1 |
| LODA | 32 random cuts, 100 bins |

The full raw results contain 279 runs. To limit compute costs, we use the intersection of seed sets for all five methods within each dataset. Four datasets (Satellite, Annthyroid, Mammography, NYC Taxi) have 10 matched seeds; Shuttle and SMTP have 3; Mulcross, Fraud, Forestcover, HTTP and Donors have 1. This gives 255 comparable runs, and the 24 additional completed Shuttle runs remain available in the raw CSV. The original paper reports 30 repetitions; our experiment is a reduced reproduction, not an exact replication. No standard deviation is reported for single-seed cells. The five large datasets come from the authors' repository, including Fraud and Donors from its HST dataset directory. We preserve the public files, including Annthyroid's 7,200 rows rather than the paper's 6,832 and HTTP's 567,498 rather than 567,497. The five large-dataset download hashes, individual run metadata and worker hardware are archived under `results/stationary_large_metadata/`. The previously exported small-dataset CSV does not retain those per-run hashes.

## Stationary ROC-AUC

Median AUC over common seeds (one observation for single-seed cells; rounded to three decimal places):

| Dataset | Seeds | oIFOR | asdIFOR | HST | RRCF | LODA |
|---|---:|---:|---:|---:|---:|---:|
| Satellite | 10 | 0.654 | 0.716 | 0.528 | 0.641 | 0.500 |
| Annthyroid | 10 | 0.681 | 0.812 | 0.627 | 0.739 | 0.500 |
| NYC Taxi | 10 | 0.558 | 0.723 | 0.342 | 0.711 | 0.500 |
| Mammography | 10 | 0.847 | 0.856 | 0.835 | 0.832 | 0.500 |
| Shuttle | 3 | 0.994 | 0.996 | 0.980 | 0.958 | 0.500 |
| SMTP | 3 | 0.873 | 0.911 | 0.842 | 0.909 | 0.500 |
| Mulcross | 1 | 0.997 | 0.952 | 0.010 | 0.826 | 0.500 |
| Fraud | 1 | 0.930 | 0.943 | 0.921 | 0.954 | 0.500 |
| Forestcover | 1 | 0.820 | 0.864 | 0.706 | 0.922 | 0.500 |
| HTTP | 1 | 1.000 | 0.999 | 0.986 | 0.995 | 0.500 |
| Donors | 1 | 0.805 | 0.771 | 0.762 | 0.614 | 0.500 |

HTTP oIFOR is 0.999799 before rounding. See `figures/stationary_auc_comparison.pdf` and `results/stationary_paper_comparison.csv` for direct comparison with Table 4 of the paper. The mean absolute deviation of the reproduced median AUC from the published median AUC is 0.0232 across all 55 dataset/method pairs, 0.00887 across the 44 non-LODA pairs and 0.0116 for oIFOR across its 11 datasets. A prominent oIFOR discrepancy is Forestcover (0.820 vs. 0.887, a difference of -0.067); it is based on one seed, and is not sufficient to establish a systematic gap. HST scores very poorly on Mulcross and NYC Taxi, in line with its poor published performance on those streams.

LODA returns exactly AUC 0.5 in all 51 completed runs. The PySAD version's histogram update behavior is a possible explanation, but the stationary CSV alone cannot establish whether the scores are constant or why. We leave the implementation and results unchanged, report the limitation explicitly, and also compute a sensitivity analysis excluding LODA. This is not evidence that LODA in general fails at anomaly detection.

## Statistical analysis

We first take the common-seed median for each dataset/method pair and rank the five methods within each dataset. Each of the 11 datasets is one statistical block, avoiding pseudo-replication of seeds and unequal dataset weights. We use the asymptotic Friedman test and Nemenyi post-hoc comparisons at alpha=0.05 (critical difference 1.839 for five methods). The finite number of datasets and the single-seed large-dataset results limit statistical power and robustness.

| Method | Mean ROC-AUC rank (ours) | Mean ROC-AUC rank (paper) | Mean runtime rank (ours) |
|---|---:|---:|---:|
| asdIFOR | 1.45 | 1.55 | 2.73 |
| oIFOR | 2.18 | 2.27 | 1.00 |
| RRCF | 2.64 | 2.45 | 5.00 |
| HST | 3.91 | 3.91 | 3.36 |
| LODA | 4.82 | 4.82 | 2.91 |

The AUC rank ordering matches the paper. Friedman rejects equal AUC ranks (chi-square=32.22, p=1.73e-6). Nemenyi finds oIFOR significantly better than LODA (adjusted p=0.000876), but does not distinguish it from asdIFOR (p=0.818), RRCF (p=0.962), or HST (p=0.0775). Lack of significant difference is not proof of equivalence. Excluding LODA, the four-method Friedman test still rejects (p=0.000451); oIFOR remains second-ranked and the oIFOR-HST comparison is significant (p=0.0257). The full pairwise tables and both sensitivity analyses are in `results/stationary_nemenyi.csv` and `results/stationary_statistics.json`. `figures/stationary_cd_auc.pdf` visualizes the five-method comparison.

## Runtime and accuracy trade-off

In the observed experiments, oIFOR has the lowest median elapsed time on every one of the 11 datasets. The across-dataset median of (baseline time / oIFOR time) is 4.87x for asdIFOR, 8.77x for HST, 41.06x for RRCF and 8.37x for LODA. The runtime rank ordering is also the same as the paper. Runtime Friedman p=2.70e-7; Nemenyi distinguishes oIFOR from HST, RRCF and LODA, but not from asdIFOR at alpha=0.05. These tests are exploratory: the workers used different CPU hardware and available RAM, and Person B ran two datasets concurrently. Absolute seconds and speedup ratios are not controlled hardware comparisons and should not be interpreted as exact algorithmic complexity ratios. `figures/stationary_runtime.pdf` shows the raw elapsed-time medians on a logarithmic scale, and `figures/stationary_cd_time.pdf` shows the runtime ranks.

Overall the reduced reproduction supports the paper's main empirical observation: oIFOR offers a strong speed/accuracy trade-off, while asdIFOR leads in mean accuracy rank. The results are close to the paper for the four non-LODA methods, subject to the reduced repetitions, public dataset differences, LODA behavior, batching and hardware caveats above.

## Contribution

Obeye Essaadani (Person B) integrated the four PySAD baselines and asdIFOR patch with the shared benchmark runner, prepared the pinned environment and Dockerfile, executed the six smaller-dataset experiments, designed the resumable large-dataset notebook and coordinated the team's distribution of the five large datasets. He ran HTTP and Donors; Person A ran Mulcross and Fraud, and Person C ran Forestcover. Person B consolidated and validated the team results, generated the stationary summary tables, statistical tests and figures, and drafted the stationary experiment and results section.

## Reference

Leveni et al., *Online Isolation Forest*, Proceedings of ICML 2024, PMLR 235. [Paper](https://proceedings.mlr.press/v235/leveni24a.html), [authors' code and data](https://github.com/ineveLoppiliF/Online-Isolation-Forest). Table 4 is the reference for the stationary comparison; the reference values used by the analysis are in `results/stationary_reference_paper.csv`.
