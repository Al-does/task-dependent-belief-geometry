# RockSample: manuscript PPO experiment

This is the provenance entry for `main.tex`'s RockSample results and appendix
(`app:rocksample-appendix`, `app:rocksample-protocol`). The experiment is
implemented in **alex-rl-experiments**, not in this paper repository.

## Exact source and runs

Source study: `experiments/rocksample_jax_2026_10/`.
Training leaf: `ppo_bmax_r7/experiment.py`, module
`experiments.rocksample_jax_2026_10.ppo_bmax_r7.experiment`.
It selects arm `d128_kl0.1` from r6; do not substitute the other r6 arms.

| Identity | Run 1 | Run 2 |
| --- | --- | --- |
| Run ID | `20261002T182024Z-ad0c3a34` | `20261002T191712Z-7f1dc1ef` |
| Training experiment revision | `3d879539f0b00bf0f3ddf64b1e63e39c0ce52ed9` | `bbe2eb56df528677381d76aed0ae5c843ff303a4` |
| Training harness revision | `180bbccdcabb8d1ad05ed68b2474f7aa0edff463` | `37b9960750ddf64a7a31b362a87cd9cfd241f38b` |
| Runtime seed / nominal seed indices | 42 / 0, 1, 2, 3 | 42 / 0, 1, 2, 3 |

Training/checkpoint metadata is in PR **#175**, head
`07c9a32e4b28728df9aba6c956cb2cd208753cee`.
Merged into `alex-rl-experiments/main` on 2026-11-06 as
`81f14de1b59395c211b8ef8c0d064ef1d4b71c3c`.
For each run, read `ppo_bmax_r7/results/<run-id>/`:
`resolved_recipe.json`, `summary.json`, `run_manifest.json`, and
`training_curves.jsonl`. The manifest records the exact training revisions;
the metadata-publication commit is not necessarily the training commit.

The analysis/report archive is in PR **#177**, revision
`0f2b16807a0cd6dc593e47b8ebddb15dcea1a464`, under
`results/belief_probe_r7_20261002/`. It contains
`rep{1,2}_seed{0,1,2,3}/update{000,001,002,003,004,005,006,009,014,020,029}.json`,
`findings.md`, and `report/{manifest.json,report.md,summary.csv,per_rock.csv}`.
Analysis JSON records adapter revision
`ee768d020bcd740bd565db3acbce70d9943a800f`, harness revision
`37b9960750ddf64a7a31b362a87cd9cfd241f38b`, JAX 0.11.1, source hashes,
checkpoint hashes, and reconstructed initialization parameter hashes.
Do not confuse analysis revisions with either run's training revision.
PR #177 merged into `main` on 2026-11-06 as
`ea6f0cb2c8457c4872e0dbf3007d50a95f266d08`; both recipe and analysis
archive are now available together on `main`.

## Environment and policy

- RockSample(5,7), fixed 5-by-5 grid; start (0,2); rocks at (1,0), (2,1),
  (1,2), (2,2), (4,2), (0,3), (3,4), with southwest-origin coordinates.
- Independent fair Good/Bad reset qualities; Check half-efficiency distance
  20; 100-step cap. See source `env.py` and the manuscript for move, Sample,
  Check, and east-exit semantics. Policy input has 31 coordinates, 12 actions.
- Pure-JAX PPO, **not RLlib training**. Source `model.py`, `ppo.py`, and
  `sweep.py` implement the policy/trainer.
- Three-layer pre-LN transformer, width 128, four heads, RoPE, per-layer
  causal lookback 32 (96 across three layers); not a strict total 32-frame
  receptive field.
- 8,192 environments times 128 steps = 1,048,576 transitions per update;
  16 epochs, 64 minibatches of 16,384, Adam learning rate 0.001.
- PPO clip 0.3, entropy 0.05, adaptive KL initial coefficient 0.2 / target
  0.1, value coefficient 0.5, value clip 1,000,000, gradient cap 0.5,
  discount 0.99, GAE lambda 0.95.
- Each agent trains 29 updates = **30,408,704** steps. Saved updates:
  **1, 2, 3, 4, 5, 6, 9, 14, 20, 29**. Initialization is exactly
  reconstructed from the recorded sweep/PPO key splits, not a saved checkpoint.
  Matched nominal seeds share initialization but diverge by update 1.
  The repetitions are not eight independent initialization seeds.

## Checkpoints and durable recovery

Each run manifest records the B2 base:
`s3://slop-bucket/experiments/rocksample_jax_2026_10/ppo_bmax_r7/<run-id>/`.
The canonical file index is `metadata/durability_manifest.json`.
Artifact-relative paths from `summary.json` are:

- Intermediate: `d128_kl0.1/seed<seed>/update<NNN>.pkl`.
- Final update 29: `d128_kl0.1/seed<seed>.pkl`.

Intermediate states omit rollouts and **cannot resume training**; final states
retain the trainer state. Verify byte counts and SHA-256 against the canonical
manifest before loading trusted pickles. Keep downloads in ignored artifacts.

Analysis drivers are `checkpoint_beliefs.py` and
`report_checkpoint_beliefs.py` at the analysis revision. The training metadata
and analysis originally lived on separate feature branches; ensure both are
present before running. Use an isolated checkout rather than overwriting work.
Example, from a checkout containing both:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --group jax python \
  -m experiments.rocksample_jax_2026_10.checkpoint_beliefs \
  experiments/rocksample_jax_2026_10/ppo_bmax_r7/results/20261002T182024Z-ad0c3a34 \
  --seed 0 --download --output experiments/rocksample_jax_2026_10/artifacts/NEW_R7/rep1_seed0
```

Use a new output directory. `--smoke --updates 1` checks execution, not the
reported scientific budget. Repeat full analysis for both runs and all seeds.
Do not use the older `belief_probe.py` default r5/r6 source selection instead.

## Measurement contract and paper figures

Every initialization/checkpoint has 512 complete **sampled-policy** episodes,
split 256 fit / 256 test by episode. Five-fold training-episode CV chooses the
affine SVD cutoff. Probe the latest position after final LayerNorm. Targets
are seven current-quality marginals and the 128-entry joint posterior;
rewards and hidden truth do not enter either target. Include reset priors;
exclude post-exit/terminal rows; no warmup exclusion. Predictions are raw,
not clipped or normalized.

The 88 records preserve actual checkpoint trajectories. Each policy supplies
its own histories, so visitation and target variance change with training.
Paired initialized-encoder controls on final-policy histories are not the
own-policy zero-step measurements. Final policies additionally have 4,096
independent behavior episodes (seed 27183, versus probe collection 9131).
Conditional-Good sampling uses hidden truth for behavioral conditioning only.
The manuscript excludes the archived scripted-history controls.

The paper generator is `figures/plot_rocksample.py`; it verifies all 88 input
hashes against the archive manifest and checks identity, budgets, initialization
matching, and update-1 divergence. See `figures/rocksample_learning_method.md`
and the other `rocksample_*_method.md` files for plotting/statistical details.
Only these two r7 runs supply the paper's RockSample probe figures and
panels (a) and (b) of `fig:rocksample`. Panel (c) and the steering tables use
the three upper-plateau agents of these runs and their 330M-step
continuations (`ppo_bmax_r7_cont330m`); see
`experiments/causal_interventions/README.md`.

Focused source tests: `tests/test_rocksample_jax_2026_10.py`,
`tests/test_rocksample_belief_probe.py`,
`tests/test_rocksample_checkpoint_report.py`. The generic exact-filter tests
belong to the shared harness. Negative per-rock affine R² is not proof of
absent information; the decoding/behavior association is not a causal result.
