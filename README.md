# Task-dependent belief geometry in deep reinforcement learning agents

Code, result files and figure scripts for the paper "Deep reinforcement
learning agents represent and use task-dependent belief geometry".

## Layout

- `paper/figures/`: the figures of the paper, the scripts that draw them, and
  a method note for each.
- `paper/experiments/`: provenance records and the compact data behind the
  figures. Start at [`paper/experiments/README.md`](paper/experiments/README.md):
  it maps every figure, table and reported number to its result files and
  code.
- `code/experiments/`: the experiment recipes and analyses the paper uses, with
  the result files it reads (run manifests, resolved recipes, checkpoint
  reports, analysis reports).
- `code/tests/`: the tests of those studies.
- `code/checkpoints.json`: the checkpoints that the frozen-checkpoint analyses
  (steering, within-class probes, RockSample diagnostics) load, with SHA-256.
  The checkpoints themselves are not distributed with this repository.
  Rerunning those analyses therefore means retraining with the recipes
  first; retrained agents will not be bit-identical to the reported ones.
- `MANIFEST.json`: the revisions this release was assembled from and the
  SHA-256 of every file.

The recipes build on the [`rl-harness`](https://github.com/Al-does/RL-Harness)
library, pinned in `code/pyproject.toml`.

## Setup

```bash
cd code
uv sync --group dev --group jax
uv run pytest -q
```

## Regenerating the figures

The Belief-Quotient Ladder, coarse-belief and Reward Relevance figures are
drawn from the JSON files in `paper/experiments/persistent_nuisance_eps02/`.
The passive token-prediction and RockSample figures read result files under
`code/experiments/`. The scripts need `matplotlib`, `numpy` and `pillow`, and
write into `paper/figures/`.

```bash
cd paper/figures
python plot_persistent_nuisance_v2_final.py --study eps02
python plot_passive_token_prediction.py
python plot_rocksample.py
python plot_rocksample_plateaus_steering.py
```

## Training and analyses

Each leaf under `code/experiments/<study>/` has one `experiment.py` that owns
its recipe; run it through the harness, for example

```bash
cd code
uv run rl-harness experiments.mess3_token_guess_cycle_2.ppo.experiment --smoke
```

The JAX studies (the Belief-Quotient Ladder, Reward Relevance and RockSample)
need the `jax` dependency group. The reports of the analyses on frozen
checkpoints are included, so every reported number can be checked against a
stored file without the checkpoints. Storage locations named in the run
manifests are private.

## Provenance identifiers

The records cite commit hashes and pull-request numbers. They identify
revisions of the private development repository from which this release was
assembled and are kept so that each result stays traceable.

## License

This repository is released under the MIT License; see `LICENSE`.
