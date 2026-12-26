# Online Isolation Forest: reproduction and extension

Project for the Data Stream Processing course (M2, IP Paris). We reproduce the paper *Online Isolation Forest* (Leveni et al., ICML 2024) and propose an extension.

## Repository structure

```
third_party/   original code of the authors (MIT license, not modified)
src/           our code: seeds, data loading, method wrappers, experiment runner
tests/         reproducibility tests
data/          datasets (not committed)
results/       one CSV line per run
figures/       generated figures
report/        scientific report
slides/        presentation
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python -m pytest
python -m src.run --method oifor --dataset toy --seeds 0 1 2
```

Results are appended to `results/runs.csv` with the columns `method, dataset, seed, config, auc, time`.

## Reproducibility

All seeds are defined in `src/seeds.py`. For a given seed, every method receives the data in the same order.

## Credits

The Online Isolation Forest implementation in `third_party/` was written by the authors of the paper. Source: https://github.com/ineveLoppiliF/Online-Isolation-Forest (MIT license).

> F. Leveni, G. Weigert Cassales, B. Pfahringer, A. Bifet, G. Boracchi. Online Isolation Forest. Proceedings of the 41st International Conference on Machine Learning, PMLR 235:27288-27298, 2024.
