# Drift experiment and multi-resolution extension

## Data preparation

We used the benchmark CSVs released with *Online Isolation Forest* [1, 2]. The preparation script drops the observation ID from the feature matrix and writes a NumPy archive with a matrix `X` and a one-dimensional vector `y`. The label `1` denotes an anomaly. `load_dataset()` reads these arrays through the same interface used by the group’s benchmark.

Satellite has 6,435 observations and 36 features, with 2,036 anomalous observations in the released binary version [2, 4]. INSECTS has 212,514 observations and 11,701 anomalies after the original filtering. Its features describe insect wingbeat measurements. Changes in temperature create five distribution changes in the stream [1, 3]. We preserved the original order and used the marked positions 51,255, 74,381, 100,944, 142,291, and 152,207. The ten-feature variant takes the first ten columns of the same stream.

We also generated 30,000 two-dimensional observations with a 5.5% anomaly probability. Before the drift, normal and anomalous observations follow unit-covariance Gaussians centered at `(0, 0)` and `(0, 4)`. From sample 15,000 onward, both means shift by `(4, 1.5)`. This produces one abrupt change while preserving the displacement between normal and anomalous populations. The generator uses seed 42.

The download script uses the published revision and verifies the shape and binary labels. The files it retrieves contain 7,200 Annthyroid observations and 567,498 HTTP observations. The paper’s table gives 6,832 and 567,497 respectively. We retained the released rows so that the source of each observation is reproducible. [Released data and scripts](https://github.com/ineveLoppiliF/Online-Isolation-Forest/tree/e528c86b77219791d026d732f618efb0c7bde3c1)

## Reproduction of the INSECTS experiment

We ran oIFOR, asdIFOR, Half-Space Trees, Robust Random Cut Forest, and LODA with seeds 42, 43, and 44 on each feature configuration. The released experiment code uses ten features and the paper describes 33 [1, 2]. Both configurations use the same input order and released model parameters. In each panel and the numerical comparison, we follow the released plotting script. We first take the median anomaly score across repetitions for each observation. We then calculate local ROC AUC using the aggregated scores in centered windows of 5,000 samples, moving ten samples at a time. The paper reports 30 executions per method. Its score archive contains 30 for oIFOR and 25 for each baseline. The three-run reproduction can be more sensitive to individual seeds. [Released plotting script](https://github.com/ineveLoppiliF/Online-Isolation-Forest/blob/e528c86b77219791d026d732f618efb0c7bde3c1/experiments/scripts/plot/plot_results_sliding_window.py)

| oIFOR measure | 10 features | 33 features |
|---|---:|---:|
| Median local AUC across window centers after score aggregation | 0.856 | 0.774 |
| Median whole-stream AUC across individual runs | 0.793 | 0.695 |
| Mean absolute difference from the released local AUC curve | 0.017 | 0.084 |

The 10-feature result follows the released reference more closely. In the nearest nonoverlapping 5,000-sample windows on either side of the first change, its local oIFOR AUC falls from 0.918 to 0.786. The archive leaves the feature configuration behind the reference uncertain. The pinned PySAD 0.2.0 implementation of LODA gives constant scores in our runs, with AUC 0.500. The standalone reproduction README describes that behavior and the baseline checks. [Figure 7 reproduction](../figures/person_c_figure7.pdf)

## Multi-resolution Online Isolation Forest

A short sliding window forgets the old distribution quickly. A long window gives the model more observations for estimating a stable distribution. The extension tests whether a fixed mixture of both time scales gives useful performance across regimes. We chose the settings before examining the drift scores, using values covered by the group’s stationary ablation. The ablation studied window sizes of 1,024 and 4,096 and split parameters of 16 and 32. The previously tested settings motivated the mixture. [Group ablation summary](../results/ablation_summary.csv)

| Setting | Window and split parameter | Trees |
|---|---|---:|
| Default | `(2048, 32)` | 32 |
| Short | `(1024, 16)` | 32 |
| Long | `(4096, 32)` | 32 |
| Mixed | `(1024, 16)` and `(4096, 32)` | 16 per pair |

We update both components with the same batch. Each component produces a score using its own Online Isolation Forest depth normalization. We combine the scores by a geometric mean weighted by the number of trees in each component. With two groups of 16 trees, the final anomaly score is

$$s_{\mathrm{mix}}(x)=\sqrt{s_{\mathrm{short}}(x)\,s_{\mathrm{long}}(x)}.$$

Every setting uses 32 trees and the depth rule in the released implementation. The mixture stores up to 5,120 row references across its two windows, including overlapping observations, compared with up to 2,048 in the default window. The experiment controls the number of trees. Each setting still retains the memory associated with its window sizes.

## Extension evaluation

We ran four forest settings on full 33-feature INSECTS, the synthetic stream, and Satellite. Seeds 0, 1, and 2 give 36 fits. The group’s runner learns each batch and then scores it. It keeps both drifting streams in order. Satellite uses identical shuffled orders across methods within each seed. The ground-truth labels enter the AUC calculation.

We report whole-stream ROC AUC and centered local AUC over 5,000 samples. To measure behavior immediately after a drift, we compute AUC on the first 2,500 samples of the new regime, average this measure across the drifts within each seed, then take the median across seeds. We also estimate a recovery delay relative to the AUC in the 2,500 observations immediately before each drift. The delay is the number of observations until the first fully post-drift 2,500-sample window reaches the pre-drift AUC minus 0.02. We inspect these windows every 250 samples and stop at the next known change or the end of the stream. An empty recovery value denotes a censored run. Recovery is an empirical proxy with a minimum reported delay of 2,500 observations.

### Results

| Setting | INSECTS | INSECTS after drift | Synthetic | Synthetic after drift | Satellite |
|---|---:|---:|---:|---:|---:|
| Default | 0.743 | 0.683 | 0.937 | 0.936 | 0.654 |
| Short | 0.721 | 0.605 | 0.959 | 0.919 | 0.625 |
| Long | 0.775 | 0.739 | 0.942 | 0.954 | 0.670 |
| Mixed | 0.698 | 0.629 | 0.962 | 0.937 | 0.619 |

The long-window setting leads on both real datasets. On INSECTS, its median whole-stream AUC is **0.775**, compared with **0.698** for the mixed forest. It also leads immediately after the INSECTS changes with **0.739**, followed by the default at **0.683** and the mixture at **0.629**. On the synthetic stream the mixture gives the highest whole-stream AUC (**0.962**). The long-window setting leads in the first 2,500 observations after the synthetic change (**0.954**). [Extension curves](../figures/person_c_extension_drift.png)

On INSECTS, the mixture and the default reach their respective recovery thresholds in 10 of 15 combinations of change point and seed. Among the recovered cases the median delays are 5,625 and 7,000 samples respectively. The long-window setting reaches its threshold in 9 cases, with a median delay of 2,500 samples among those cases. Lower pre-change AUC produces a lower recovery threshold. The threshold and the number of censored cases therefore matter when interpreting the delays.

The measured median update-and-score time on INSECTS is 225.4 seconds for the mixture and 223.4 seconds for the default. These are elapsed times from concurrent processes. They describe the recorded runs. A serial, dedicated timing study would be needed to estimate isolated per-model overhead. The 36 fits ran with Python 3.12 and NumPy 2.3.5. The group’s Python 3.10 environment with its pinned dependencies passed all 20 tests and loaded Satellite through the command-line runner. [Per-run results](../results/person_c/extension_runs.csv)

## Conclusion

The INSECTS reproduction shows how anomaly ranking can deteriorate after a change in the stream. The ten-feature run gives a closer match to the released Figure 7 reference under our evaluation. The feature choice should therefore be stated explicitly whenever the reproduction is compared with the paper.

The fixed mixture has a benefit on whole-stream AUC in the controlled synthetic case. On the two real datasets in this study, the long-window setting is the better global ranking model, and it also gives the strongest early post-drift AUC on both drifting streams. These results support reporting per-regime performance and censored recovery counts alongside aggregate scores. They are descriptive estimates from three seeds. More drift types and repetitions would help assess how consistently the memory settings work across streams. An adaptive weighting scheme would be a separate experiment that needs a rule chosen without access to future labels.

## References

1. Leveni, F., Weigert Cassales, G., Pfahringer, B., Bifet, A., and Boracchi, G. (2024). *Online Isolation Forest*. ICML, PMLR 235, 27288–27298. [Paper](https://proceedings.mlr.press/v235/leveni24a.html)
2. Leveni et al. *Online Isolation Forest* reference implementation, data, and experiment scripts. Revision `e528c86b77219791d026d732f618efb0c7bde3c1`, MIT license for the implementation. [Source repository](https://github.com/ineveLoppiliF/Online-Isolation-Forest/tree/e528c86b77219791d026d732f618efb0c7bde3c1)
3. Souza, V. M. A., Reis, D. M. D., Maletzke, A. G., and Batista, G. E. A. P. A. (2020). *Challenges in Benchmarking Stream Learning Algorithms with Real-world Data*. Data Mining and Knowledge Discovery 34, 1805–1858. [Paper](https://doi.org/10.1007/s10618-020-00698-5) · [Data repository](https://sites.google.com/view/uspdsrepository)
4. *Statlog (Landsat Satellite)*. UCI Machine Learning Repository. We used the binary anomaly benchmark CSV released by Leveni et al. [Original classification dataset](https://archive.ics.uci.edu/dataset/146/statlog+landsat+satellite) · [Binary benchmark CSV](https://media.githubusercontent.com/media/ineveLoppiliF/Online-Isolation-Forest/e528c86b77219791d026d732f618efb0c7bde3c1/datasets/stationary/ifor/Satellite.csv)
5. Yılmaz, S. F., and Kozat, S. S. (2020). *PySAD: A Streaming Anomaly Detection Framework in Python*. [Preprint](https://arxiv.org/abs/2009.02572) · [Source repository](https://github.com/selimfirat/pysad)

## Contribution

Youssef EL MOURID, Person C, was responsible for the dataset preparation pipeline, the 10-feature and 33-feature INSECTS reproduction, and the synthetic drift stream. His contribution includes the implementation and evaluation of the multi-resolution forest and the corresponding figures, report section, and presentation slides.
