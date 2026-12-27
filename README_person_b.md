# Person B — baseline integration

The four PySAD 0.2.0 baselines use the team's common runner:
`asdifor`, `hst`, `rrcf`, `loda`. Their defaults match the tree/cut
counts and principal hyperparameters of the published comparison code.

Install the dependencies under Python 3.10 and run:

- `python -m pytest -q`
- `python -m src.run --method asdifor --dataset toy --seeds 42 --set num_trees=8 --out results/checkpoint1_toy.csv`
- `python -m src.run --method hst --dataset toy --seeds 42 --set num_trees=8 max_depth=8 --out results/checkpoint1_toy.csv`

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
Neither is a paper reproduction. The full reproduction still requires
real datasets, repeated seeds, exact evaluation windows, batch splitting,
and timing conventions. Use the paper's dataset order and keep INSECTS
chronological.

Original benchmark:
https://github.com/ineveLoppiliF/Online-Isolation-Forest/tree/main/experiments/scripts/test

PySAD documentation:
https://pysad.readthedocs.io/en/v0.2.0/

Docker: `docker build -t p1o1 .` then `docker run --rm p1o1`.
The Dockerfile must be tested on a machine with Docker enabled.
