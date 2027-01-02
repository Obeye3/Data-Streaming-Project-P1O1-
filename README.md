# Online Isolation Forest: reproduction and extension

[![Reproducibility](https://github.com/Obeye3/Data-Streaming-Project-P1O1-/actions/workflows/reproducibility.yml/badge.svg)](https://github.com/Obeye3/Data-Streaming-Project-P1O1-/actions/workflows/reproducibility.yml)

Project P1O1, Data Stream Processing, M2 Data Science, Institut Polytechnique de Paris, 2026-2027.

**Authors:** Mohamed Yassine AOUIDET, Obeye ESSAADANI, Youssef EL MOURID

**Report:** [report/oIFOR_Report_grp21.pdf](report/oIFOR_Report_grp21.pdf)

**Slides:** [slides/P1O1_Presentation.pptx](slides/P1O1_Presentation.pptx)

## Project description

Online Isolation Forest (oIFOR) detects anomalies in a data stream. It keeps a forest of random trees that grow when points arrive and shrink when old points are forgotten, so the forest is never rebuilt. This project reproduces the paper *Online Isolation Forest* (Leveni et al., ICML 2024) and extends it. We:

1. compare oIFOR with asdIFOR, HST, RRCF and LODA on the 11 stationary datasets of the paper;
2. compare the public code with the paper, and measure the effect of each setting of oIFOR;
3. reproduce the experiment under concept drift on the INSECTS stream;
4. test an extension: a forest that mixes a short and a long memory window.

## Main results

| Question | Answer |
|---|---|
| Do we find the published accuracy? | Yes. The mean gap to the published AUC is 0.009 for the four methods other than LODA, and the order of the mean ranks is the same as in the paper. |
| Is oIFOR the fastest? | Yes, on all 11 datasets. Its advantage over asdIFOR falls from 34 times on Satellite to 1.7 times on Donors, because the PySAD version of asdIFOR is very slow during its first window. |
| Does the code follow the paper? | Not exactly. With the default settings, the depth limit of the trees is 3 in the code and 6 in the paper. The published AUC values match the code. The formula of the paper is significantly better on 3 of 5 datasets. |
| What happens under drift? | No method keeps its AUC after a change. Our curves match the published figure with 10 features, while the paper describes 33. |
| Does the extension help? | No. The mixed forest is never significantly better than a forest with one window. One long window does at least as well. |

| Mean rank over 11 datasets | asdIFOR | oIFOR | RRCF | HST | LODA |
|---|---:|---:|---:|---:|---:|
| AUC, ours | 1.45 | 2.18 | 2.64 | 3.91 | 4.82 |
| AUC, paper | 1.55 | 2.27 | 2.45 | 3.91 | 4.82 |
| Run time, ours | 2.73 | **1.00** | 5.00 | 3.36 | 2.91 |
| Run time, paper | 2.73 | **1.00** | 5.00 | 3.45 | 2.82 |

## Repository structure

```text
src/                 data preparation, method wrappers, experiments and analysis
  methods/           oIFOR wrapper, four baselines, mixed forest (extension)
  seeds.py           all the random seeds
third_party/         original oIFOR code of the authors (MIT licence, not modified)
person_c_insects/    separate package for the INSECTS drift experiment
tests/               automatic tests
notebooks/           depth comparison, and Google Colab benchmark runs
data/                datasets (downloaded by a script, not committed)
results/             raw results and summaries (CSV)
figures/             figures of each experiment
report/              final report (PDF) and its LaTeX sources in report/paper/
slides/              presentation
```

## Installation

The project needs **Python 3.10**. All package versions are fixed in `requirements.txt`.

Linux or macOS:

```bash
git clone https://github.com/Obeye3/Data-Streaming-Project-P1O1-.git
cd Data-Streaming-Project-P1O1-
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
git clone https://github.com/Obeye3/Data-Streaming-Project-P1O1-.git
cd Data-Streaming-Project-P1O1-
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Docker, which also runs the tests:

```bash
docker build -t p1o1 .
docker run --rm p1o1
```

## Quick check (a few minutes, no download)

```bash
# 1. run the tests
python -m pytest -q

# 2. run oIFOR on a small generated dataset: the AUC must be 0.957962
python -m src.run --method oifor --dataset toy --seeds 0 --out results/verification/toy.csv

# 3. rebuild the benchmark tables, tests and figures from the saved runs
python -m src.analyze_stationary --out results/verification/stationary --figures results/verification/figures
```

GitHub Actions runs the same checks in Docker after every push to `main`.

## Datasets

```bash
python -m src.prepare_data          # six smaller stationary datasets, INSECTS and the synthetic stream
python -m src.prepare_data --all    # also the five large datasets
```

The script downloads the files released by the authors ([source](https://github.com/ineveLoppiliF/Online-Isolation-Forest/tree/e528c86b77219791d026d732f618efb0c7bde3c1/datasets)), checks their size, and saves each one as `data/<name>.npz` with the arrays `X` and `y` (1 = anomaly). It also generates the synthetic stream with a fixed seed.

| Name in the code | Points | Features | Anomalies |
|---|---:|---:|---:|
| `satellite` | 6,435 | 36 | 31.64% |
| `annthyroid` | 7,200 | 6 | 7.42% |
| `nyc_taxi_shingle` | 10,273 | 48 | 5.22% |
| `mammography` | 11,183 | 6 | 2.32% |
| `shuttle` | 49,097 | 9 | 7.15% |
| `smtp` | 95,156 | 3 | 0.03% |
| `mulcross` | 262,144 | 4 | 10.00% |
| `fraud` | 284,807 | 29 | 0.17% |
| `forestcover` | 286,048 | 10 | 0.96% |
| `http` | 567,498 | 3 | 0.39% |
| `donors` | 619,326 | 10 | 5.93% |
| `insects` (or `insects_10` for the first 10 features) | 212,514 | 33 | 5.51% |
| `synthetic_drift` | 30,000 | 2 | 5.50% |

The released files of Annthyroid and Http have a slightly different number of points from the paper (6,832 and 567,497). We kept the released files.

## Reproducing the main results

All raw results are saved in `results/`. The commands below compute them again, from the root of the repository and after the download of the datasets.

### 1. Benchmark of the five methods (report, Section 5)

One run, which takes a few seconds:

```bash
python -m src.run --method oifor --dataset satellite --seeds 0 --out results/verification/benchmark.csv
```

The AUC must be 0.630069. Replace `oifor` by `asdifor`, `hst`, `rrcf` or `loda`, and `satellite` by any dataset of the table above. We used seeds 0 to 9 on the four smallest datasets, 0 to 2 on Shuttle and SMTP, and 0 on the five largest. All the runs together take about 30 hours on one core. The two Colab notebooks `P1O1_Person_B_Checkpoint_2.ipynb` and `P1O1_Large_Datasets_Team.ipynb` contain the full runs.

Tables, statistical tests and figures:

```bash
python -m src.analyze_stationary
```

oIFOR on ForestCover with ten seeds:

```bash
python -m src.run --method oifor --dataset forestcover --seeds 0 1 2 3 4 5 6 7 8 9 --out results/verification/forestcover.csv
```

Time of asdIFOR and oIFOR at the start of the stream and after it:

```bash
python -m src.startup_cost --datasets satellite annthyroid mammography shuttle smtp --out results/verification/startup_cost.csv
```

### 2. Paper against code, and effect of the settings (Sections 3 and 6)

```bash
# depth formula, eta, omega and number of trees: 2,250 runs, about 6 core-hours
python -m src.ablation --jobs 4
python -m src.plot_ablation

# depth limit around omega = 2048: 900 runs, of which 150 come from the previous step
python -m src.depth_threshold --jobs 4
python -m src.plot_depth_threshold
```

These scripts skip the runs that are already saved. To compute some of them again, write to another file:

```bash
python -m src.ablation --datasets annthyroid --seeds 10 --jobs 2 --out results/verification/ablation.csv
```

The first comparison of the two depth formulas is in `notebooks/depth.ipynb`. In the code, the formula of the paper is the option `paper_depth=true`:

```bash
python -m src.run --method oifor --dataset annthyroid --seeds 0 --set paper_depth=true --out results/verification/depth.csv
```

### 3. INSECTS drift experiment (Section 7)

This experiment has its own environment, tested with Python 3.12:

```bash
cd person_c_insects
python -m pip install -r requirements.txt
python -m pip install --no-deps pysad==0.2.0
python prepare_data.py
python verify_reproduction.py
python run_experiment.py --workers 4
python summarize_results.py --download-reference
```

`--download-reference` downloads the scores released by the authors (313 MB).

### 4. Extension: forest with two windows (Section 8)

```bash
# four forests on INSECTS, the synthetic stream and Satellite, 3 seeds
python -m src.person_c_extension --workers 4
python -m src.plot_person_c_extension

# 30 seeds on the synthetic stream and Satellite
python -m src.person_c_extension --datasets synthetic_drift satellite --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 --workers 4 --out results/extension_30seeds
```

### 5. Figures and tables of the report

```bash
cd report/paper
python figures.py
```

`latexmk -pdf main.tex` then builds the PDF. `python leaf_depth.py` measures again the depth of the leaves given in Section 3.

### Where each result is saved

| Result | Raw runs | Summary |
|---|---|---|
| Benchmark | `results/stationary_reproduction.csv` | `results/stationary_summary.csv`, `stationary_paper_comparison.csv`, `stationary_statistics.json` |
| ForestCover, 10 seeds | `results/forestcover_seeds.csv` | in the report |
| Start of asdIFOR | `results/startup_cost.csv` | in the report |
| Settings and depth formula | `results/depth.csv`, `results/ablation.csv` | `results/ablation_summary.csv` |
| Depth limit | `results/depth_threshold.csv` | `results/depth_threshold_summary.csv` |
| INSECTS | `results/person_c/insects_runs.csv` | `results/person_c/insects_reference_comparison.csv` |
| Extension | `results/person_c/extension_runs.csv`, `results/extension_30seeds/extension_runs.csv` | `extension_summary.csv` in the same folders |

## Reproducibility

- **Seeds.** `src/seeds.py` defines them. One seed fixes the order of the points and the randomness of the model. For a given seed, all methods see the same stream.
- **Same results on different machines.** We ran oIFOR 43 times with the same dataset and seed on two computers with different Python versions. The AUC was identical to six decimals.
- **Protocol.** Points arrive in batches of 100. Each batch is learned and then scored, as in the paper. Labels are used only to compute the AUC.

## Limitations

- Most experiments use fewer runs than the 30 of the paper. The five largest datasets have one seed in the benchmark.
- LODA gives an AUC of 0.500 in all our runs, because the PySAD 0.2.0 version sets its projections to zero. We report it as it is.
- The run times come from different machines, so they are descriptive.

## Team

| Member | Main work |
|---|---|
| Mohamed Yassine AOUIDET | oIFOR wrapper, seeds and common runner, comparison of the paper with the code, study of the settings, benchmark on Mulcross and Fraud |
| Obeye ESSAADANI | four baselines, Docker and automatic checks, benchmark on the other stationary datasets except ForestCover, statistical analysis |
| Youssef EL MOURID | data preparation, INSECTS experiment, mixed forest (extension), benchmark on ForestCover |

More details: [baselines](README_person_b.md), [benchmark analysis](README_person_b_results.md), [INSECTS package](person_c_insects/README.md), [INSECTS results and extension](README_person_c.md).

## Credits

The oIFOR implementation in `third_party/` was written by the authors of the paper and is used under its MIT licence: https://github.com/ineveLoppiliF/Online-Isolation-Forest. The baselines come from [PySAD](https://github.com/selimfirat/pysad) 0.2.0.

> F. Leveni, G. Weigert Cassales, B. Pfahringer, A. Bifet, G. Boracchi. Online Isolation Forest. *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235:27288-27298, 2024. [Paper](https://proceedings.mlr.press/v235/leveni24a.html)
