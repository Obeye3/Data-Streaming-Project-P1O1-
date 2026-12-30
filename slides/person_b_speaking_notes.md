# Person B — Stationary results oral rehearsal

**Target: 3 min 40 s to 4 min**, inserted after Person A's method section and before Person C's drift/extension section. The four slides are already designed as a section of the team's presentation, so no additional cover is needed. The slide notes include the same supporting evidence and qualifications.

## Slide 1 — Experimental setup (50 s)

We evaluated Online Isolation Forest against four streaming baselines: asdIFOR, Half-Space Trees, Robust Random Cut Forest and LODA, using the eleven stationary datasets from the authors' benchmark. For each dataset and seed, all methods receive the same shuffled stream. We process batches of 100 observations, update each model, and then score the batch. We compute global ROC-AUC with the labels, which are not used to train the models, and measure computation time in the update and score loop.

Because some datasets are expensive, we ran ten seeds on four datasets, three on Shuttle and SMTP, and one on the five largest datasets. We completed 279 runs, and used the 255 runs with shared seeds across the five methods to make fair comparisons.

## Slide 2 — Accuracy (55 s)

Here we compare oIFOR's AUC with Table 4 of the paper. Most numbers are quite close. The largest oIFOR difference is on Forestcover, where our score is 0.820 instead of 0.887, although we have only one seed for this dataset. Looking at the average ranking of all five methods, we obtain exactly the same order as in the paper. asdIFOR comes first and oIFOR comes second, followed by RRCF, HST and LODA. Across the four non-LODA methods, the mean absolute deviation from the paper is only 0.0089 AUC. Our reduced experiment therefore reproduces the main accuracy pattern reasonably well.

## Slide 3 — Runtime (45 s)

The clearest advantage is computational efficiency. For each dataset, we divide each baseline's median execution time by oIFOR's time and then take the median across all eleven datasets. oIFOR is the fastest on every dataset, giving roughly five times faster execution than asdIFOR and forty-one times faster than RRCF in our measurements. It also has the best possible average runtime rank of one. These ratios should be interpreted with caution: the workers ran on different CPU runtimes, and HTTP and Donors were executed concurrently. Nevertheless, the observed relative ordering agrees with the paper.

## Slide 4 — Statistical analysis and limitations (65 s)

To account for repeated seeds without giving small datasets more weight, we use each dataset as one statistical block and compare median AUC ranks. The Friedman test rejects the hypothesis of equal ranks. The Nemenyi diagram shows which methods the post-hoc comparison cannot distinguish. Although asdIFOR ranks first on accuracy, the difference between oIFOR and asdIFOR is not statistically significant. This does not prove equivalence, but it supports the observed speed and accuracy trade-off.

One important limitation is LODA: every run returned AUC 0.5. We retain those results and repeat the analysis excluding LODA. The main ranking is unchanged. We also used fewer repetitions than the paper and heterogeneous hardware. Overall, our reduced reproduction supports the main empirical observation that oIFOR combines competitive anomaly detection accuracy with much faster execution. We will now move on to the non-stationary evaluation and our proposed extension.

## Likely questions

**Why use ROC-AUC?** It assesses how well anomaly scores rank anomalous observations above normal ones, without choosing one detection threshold. A value of 0.5 is chance-level discrimination; close to 1 is strong ranking. It is not precision or calibration, and may be less informative than PR-AUC on extremely rare anomalies.

**Why not use 30 seeds like the paper?** Compute constraints. The five largest datasets have only one seed, and RRCF was particularly slow. We explicitly report our reduced protocol; we cannot estimate variance on the single-seed datasets.

**Why 255 matched runs instead of 279?** Shuttle had extra completed runs for some methods. We preserve them in the raw CSV but compare the same seed set across all five methods. Each dataset has equal weight in the statistical tests.

**Why Friedman and Nemenyi instead of a t-test?** Five methods are paired across datasets. Friedman is a rank-based omnibus test; Nemenyi accounts for multiple pairwise comparisons. The 11 datasets are the blocks, not the 255 seeds. The test is asymptotic and only 11 blocks limits power. A nonsignificant difference is not proof of equal performance.

**Why does LODA always return AUC 0.5?** That is the observed result from the PySAD 0.2.0 implementation and our benchmark protocol. Earlier smoke tests suggest histogram-update behavior may be relevant, but the aggregated CSV cannot prove exactly why. We do not claim that LODA intrinsically fails; we report the anomaly, retain all results, and test sensitivity without it.

**What about HST on Mulcross and NYC Taxi?** HST is also weak in the original paper for these datasets. It initializes its feature bounds from the full dataset, matching the paper's implementation but not strict causal calibration.

**Why do your runtimes differ from the paper?** Hardware, implementation environment, and concurrent jobs are different. We compare elapsed learn-and-score time and report rank/ratios descriptively rather than claiming hardware-controlled throughput or asymptotic complexity.

**Are these exactly the same datasets?** All five large datasets come from the authors' repository. Public Annthyroid has 7200 instead of 6832 rows, and HTTP has 567498 instead of 567497. We preserve all public rows and document source hashes for large datasets. We used fixed batches of size 100, rather than the original near-equal array_split batches.

**What exactly did you contribute?** Baseline integration into the common runner, patched asdIFOR constructor, pinned dependencies and Dockerfile, six smaller-dataset benchmarking notebook, resumable large-dataset notebook and assignment coordination, HTTP and Donors runs, combined results and statistical tests, stationary figures and report section, and reproducibility workflow.

**How can someone reproduce the report quickly?** Use Python 3.10 with the pinned requirements, then run `python -m src.analyze_stationary` from the repository root. It regenerates the stationary tables and figures directly from the saved CSVs in seconds/minutes. Checking the Docker build and toy smoke test does not require the real data or rerunning the large benchmarks.
