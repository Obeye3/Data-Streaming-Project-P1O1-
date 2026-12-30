# Person B — baseline integration

The four PySAD 0.2.0 baselines use the team's common runner:
`asdifor`, `hst`, `rrcf`, `loda`. Their defaults match the tree/cut
counts and principal hyperparameters of the published comparison code.

Install the dependencies under Python 3.10 and run:

- `python -m pytest -q`
- `python -m src.run --method asdifor --dataset toy --seeds 42 --set num_trees=8 --out results/verification/baselines.csv`
- `python -m src.run --method hst --dataset toy --seeds 42 --set num_trees=8 max_depth=8 --out results/verification/baselines.csv`

The team runner learns all observations in a batch, then scores that batch,
as in the authors' benchmarking scripts. HST uses full-dataset feature
bounds, matching those scripts; this is not strictly causal calibration.
The asdIFOR constructor patch is local to the wrapper. LODA is deliberately
left as implemented in PySAD 0.2.0. Its histogram update behavior can produce
weak or constant scores, especially in the earlier point-wise smoke test.

`results/smoke_synthetic_person_b.csv` records the earlier separate
4-model synthetic warm-up test (not comparable to the team runner).
`results/checkpoint1_toy.csv` records the new 5-model functional test on
the team's toy data with one seed and reduced model sizes.
Neither is a paper reproduction. The completed stationary reproduction and its actual protocol are described in [README_person_b_results.md](README_person_b_results.md). The INSECTS reproduction preserves chronological order; see [README_person_c.md](README_person_c.md).

Original benchmark:
https://github.com/ineveLoppiliF/Online-Isolation-Forest/tree/main/experiments/scripts/test

PySAD documentation:
https://pysad.readthedocs.io/en/v0.2.0/

Docker: `docker build -t p1o1 .` then `docker run --rm p1o1`.
The automated Docker and analysis verification status is available in [GitHub Actions](https://github.com/Obeye3/Data-Streaming-Project-P1O1-/actions/workflows/reproducibility.yml).
