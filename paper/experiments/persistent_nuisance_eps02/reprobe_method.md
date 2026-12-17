# Persistent-nuisance emission-epsilon-0.02 decoding

## Full-belief versus quotient comparison and A/B mixing

`compare_coarse.py` and `coarse_comparison.json` add a final-checkpoint
comparison for all 15 seeds (42–56) in Reward-State and Full-State Quotient.
They use source revision `b3db18a1` and checkpoint SHA-256 values matching
the previously manifest-verified campaign. Cached checkpoint files must
already exist under the original scratch directory; missing or mismatched
files fail rather than falling back to another checkpoint. Per-run resumable
results stay under ignored `coarse_comparison_jobs/`, versioned separately
from the original campaign. Eight spawned workers use distinct CPU affinities
and the shared thread caps; worker count is capped to available CPUs.

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$SOURCE" "$PYTHON" \
  experiments/persistent_nuisance_eps02/compare_coarse.py \
  --source "$SOURCE" --scratch "$SCRATCH" --workers 8
```

The merged-token target runs the full three-state forward filter from the
recipe's uniform initial distribution, replacing A/B emissions with their
sum and preserving C. It updates on complete episode prefixes, using the
preceding executed action, conditions on the reset token without a transition,
then excludes the first 64 rows of each episode. Its state-3 posterior is
probed using the original 60k/80k greedy fit/test streams,
`split(fold_in(PRNGKey(seed), 2))`, post-final-layernorm embeddings, affine
ridge 1e-6 and highest matmul precision. Full-State is not strongly lumpable:
this is a **merged-token filter**, not an exact quotient. For Reward-State,
the merged target is asserted equal to `coarse_b` on both streams in every
seed (maximum difference 6.66134e-16). All 30 original CPU full-belief probe
scores and 15 original quotient scores are reproduced within rtol 1e-8,
atol 1e-10.

Final means of per-seed 1-R²:

| Condition | Full belief b | Merged-token state-3 posterior | Ordering |
|---|---:|---:|---|
| Reward-State Quotient | 0.1018708619 | 0.0158214382 (exact c[B]) | c better, 15/15 |
| Full-State Quotient | 0.0316165476 | 0.0452877839 (not an exact quotient) | b better, 15/15 |

The new coarse figure compares Reward-State `scalars.belief` versus
`scalars.coarse_b`, paired CPU results at all 26 checkpoints; it no longer
compares rho versus c. Initialization means are 0.1513878351 versus
0.3115238143 (b better in 13/15 seeds); training reverses the ordering.
The final ratio of means is 6.4388 and the minimum per-seed ratio is 4.4069.
Each error is normalized by its own target variance: b has three components
and c is effectively one-dimensional. With b reconstructed from rho and
delta, per-row squared error is `1.5 e_rho^2 + 0.5 e_delta^2`; 89.3858% of
the summed final Reward-State b SSE is the delta term. Thus this is the
preceding state-1/state-2 accessibility result restated as model comparison,
not independent evidence. The near-identical rho/c comparison instead leaves
only 0.187741% unexplained variance when rho is regressed affinely on exact c
within each seed's test rows (mean over seeds); c probe error remains lower
in 15/15 seeds, 0.0158214382 versus 0.0173380258.

For the behavioural check, each seed uses 512 complete 1,024-step greedy
episodes with **no warmup exclusion**, including reset steps. Reward is
pre-transition state-3 occupancy. Original and mixed environments share the
key `fold_in(PRNGKey(seed), 3)` but each evolves under its own closed-loop
actions; this is not replay of the original action history. In the mixed
environment, states 1 and 2 emit A and B equally while preserving their
combined probability and C probability. State 3 is already symmetric.
This is distributionally equivalent to fair replacement of every A/B token.

| Condition | Original occupancy | Mixed occupancy | Mixed minus original |
|---|---:|---:|---:|
| Reward-State Quotient | 0.4301518758 | 0.4304931641 | +0.0003412882 |
| Full-State Quotient | 0.4119125366 | 0.3057378133 | -0.1061747233 |

Reward-State per-seed changes range from -0.0050125122 to +0.0077819824;
Full-State drops in all 15 seeds. The Full-State merged-target seed-42–44
errors, 0.04084141, 0.04677926, 0.04616697, match the supplied scratch
expectation to its reported precision. Reward occupancies need not match
scratch samples exactly because the scratch random keys were unspecified.
This check supports behavioural insensitivity to A/B in Reward-State, not
absence of that information from its representation: delta error is still
0.2405197993 (R² 0.7594802007). Probing remains descriptive linear
accessibility, not evidence of causal use. The old cycle-7 TV figure's
in-text reference is removed; the appendix itself is unchanged.

## Provenance and isolation

Experiment PR #234, merged source revision **`b3db18a1`**, supplies only the
transformer leaves under:

- `belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11`:
  `variant_{1,2,3}_transformer`;
- `reward_factors_persistent_nuisance_eps02_jax_temp15_ctx32_2026_11`:
  `{reward_both,reward_factor_1}_transformer`.

Paths are relative to the experiment checkout's `experiments/` directory.
The seed-42-only `cont4b` continuation study is excluded. Each condition has
15 independent runs, seeds 42–56. `study_audit.json` records completion,
saved probe sites/protocols, quotient applicability and final greedy rewards;
`b2_checkpoint_audit.json` independently checks live checkpoint presence and
size against all 75 canonical durability manifests. That B2 audit is not a
full download/hash audit of all 7,650 checkpoints. Every checkpoint actually
used in the re-probe campaign is downloaded and SHA-256 verified separately.

The shared adapters remain in `../persistent_nuisance_v2/`; `--study eps02`
selects these source roots, source revision and this sibling output directory.
The v2 JSON/NPZ files and method notes are excluded from this branch. Scratch data use
a distinct ignored experiment `artifacts/eps02-reprobe/` directory. Per-job
outputs record the source revision as well as the run ID, checkpoint hash,
step, CPU affinity, probe scores and control fitting metadata. Legacy v2
primary caches cannot be reused for this study.

## Environment and numerical quotient audit

In manuscript state/token order, the factor emission matrix is

```
       A       B       C
1   0.1125  0.0375  0.85
2   0.0375  0.1125  0.85
3   0.01    0.01    0.98
```

This is **emission** epsilon 0.02, not epsilon-greedy exploration. The v2
baseline transitions, action odds-tilt effect size 2.5, uniform initial
distribution, architecture and training recipe are otherwise unchanged:
temperature 1.5, exploration epsilon 0, entropy coefficient 0, target 2B
environment steps. Reward is pre-transition occupancy of state 3. Reset
emits from the initial state; an executed action transitions before the next
token emission. Beliefs condition on tokens and executed actions, not reward.
Reward Relevance uses two independent Full-State Quotient factors with
Kronecker dynamics and emissions; Joint Reward sums both occupancy rewards,
while Unrewarded Factor 2 scores factor 1 only.

For every ladder recipe, `audit_study.py` sums transition destinations over
`{1,2}` and `{3}`, then compares source states 1 and 2 under every action.
Both Trivial Quotient and Reward-State Quotient have exactly zero numerical
transition-class discrepancy and zero merged-emission discrepancy. Full-State
Quotient has action-wise discrepancies `[0, 0.023667513945838436,
0.023667513945838436]` (Noop, Tilt X, Tilt Y), so its exact two-class quotient
filter is **not applicable**. These conclusions are computed from the new
recipes, not inherited from v2 condition labels.

The exact quotient filter observes `{A,B}` versus `{C}`. It starts from the
merged prior, conditions on the reset token, and thereafter applies the
preceding executed action's lumped transition followed by the merged token
likelihood. Complete episode prefixes are filtered before warmup masking.
Its reward-class posterior `c[B]` differs from the full-token posterior
`rho=b3`: A or B no longer rules out state 3, and the discarded A/B distinction
can affect the full filter. `reprobe_summary.json` reports the maximum and
row-weighted mean absolute difference across all applicable test rows;
each job also retains its own maximum, mean and row count. The quotient
recursion is float64; original JAX full beliefs are float32. A regression
test compares the quotient recursion with independent three-state filtering
of the merged observations, and separately demonstrates disagreement with
the fine-token filter.

## Checkpoints, probes and controls

All saved curves have 102 shared measurements: initialization at 0, then
19,922,944-step increments through 2,012,217,344. This is the realized
rollout-boundary cadence, not a 2M realized cadence. The CPU campaign selects
indices `0,1,2,3,4,5,10,...,100,101`: **26 checkpoints × 75 runs = 1,950 jobs**.
Eight spawned workers each have a single-CPU affinity; BLAS/JAX threads are
capped and every rollout/replay uses `jax.default_matmul_precision("highest")`.
Atomic run-by-checkpoint JSONs make the campaign resumable.

Primary ladder probes use the saved recipe, original greedy rollout key
`fold_in(PRNGKey(seed), 2)` split into independent fit/test trajectories,
60,000/80,000 scored rows, 64-step per-episode warmup, and affine ridge 1e-6.
Full belief, rho and delta=b1-b2 are fit separately to the same features and
rows; applicable conditions also fit `c[B]`. Ladder features are
post-final-layer-normalization embeddings (`embedding` in saved reports).
Reward Relevance uses pre-final-layer-normalization residuals (`residual`).
Archived full-belief and reward-factor F1/F2 errors supply the main figure
curves, except for the single explicitly flagged CPU full-belief rerun
median described below. CPU full-belief measurements are retained for
saved-versus-recomputed validation. Reward-factor primary probes are not
recomputed; their CPU campaign supplies frozen controls only.

Frozen shuffle and random-input controls retain exactly the historical
protocol specified here:

- 20,000 independent fit/test rows each, after a **128-step per-episode mask**,
  matching four layers with 32-frame banded windows (effective lookback 128);
- original greedy streams `(700,)` and `(701,)` through harness seed helpers;
- paired current-token/previous-action shuffling within complete episode
  prefixes with reset fixed, or empirical sampling with replacement from
  separate reset/non-reset pools, excluding unused final-episode suffixes;
- frozen-network replay against **original unmodified exact belief targets**,
  not beliefs recomputed from the modified inputs; full belief for ladder,
  exact F1/F2 marginals for Reward Relevance;
- original modification streams `(0,)`, `(1,)`, with child `(1,)` for test;
- original `analysis.probes.controls.fit_grouped_affine`, five complete-episode
  folds, relative SVD cutoffs `(1e-12,1e-8,1e-4,1e-2)`, sample-weighted training
  CV MSE, then refit on all training rows; test rows never select a cutoff;
- fitting seed offsets `seed+1`/`seed+2` for ladder shuffle/random input, and
  `seed+1`/`seed+2` for reward factors F1/F2 under either control.

These are descriptive accessibility controls, not causal interventions or
calibrated permutation tests. Decoding is distinct from task performance.
Greedy rewards are the saved held-out post-warmup rollout metrics, not
full-episode training returns or certified optimality gaps. The source study
asserts no analytic optimum for this emission matrix. The audit flags only
descriptively low seeds (below condition mean minus three sample SDs) and
retains all per-seed rewards, minima and maxima for inspection.

## Simplexes and statistics

The historical paired median-rank rule selects **seed 46**: rank final saved
full-belief errors within each condition, then minimize worst absolute distance
from median rank, summed distance and seed. Selection ranks are saved in the
protocol metadata. Each final-checkpoint NPZ retains 20,000 paired exact/raw
decoded beliefs and unique test-row indices, sampled without replacement from
the primary 80,000 test rows using stream `(305,)`. Scores use raw predictions;
the renderer projects only for planar display. Its R² labels are computed from
the displayed NPZ data, never hard-coded.
The simplex row was dropped from the ladder figure; the three NPZ files are
no longer plotted and are not part of this release.

All plotted errors are seed-level `1-R²`, averaged arithmetically over 15 seeds.
Pointwise 95% bands use 50,000 complete-seed bootstrap replicates with fixed
seed 20260921. They summarize training-seed variation, not timestep-level or
probe-fitting uncertainty. Figure summaries retain the plotted statistics;
the compact trajectory/re-probe JSONs retain the per-seed measurements.

## Reproduction

From the paper worktree with the provisioned experiment Python environment and
B2 credentials (kept only in environment variables):

```bash
PYTHON=/home/ubuntu/repos/alex-rl-experiments/.venv/bin/python
SOURCE=/home/ubuntu/repos/alex-pr234 # detached at b3db18a1
SCRATCH="$SOURCE/experiments/belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11/variant_2_transformer/artifacts/eps02-reprobe"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$SOURCE"
$PYTHON experiments/persistent_nuisance_v2/snapshot.py --study eps02 --source "$SOURCE"
$PYTHON experiments/persistent_nuisance_v2/audit_study.py --study eps02 --source "$SOURCE"
$PYTHON experiments/persistent_nuisance_v2/audit_b2_checkpoints.py --source "$SOURCE" --snapshots experiments/persistent_nuisance_eps02
$PYTHON experiments/persistent_nuisance_v2/reprobe.py --study eps02 --source "$SOURCE" --scratch "$SCRATCH" --workers 8 --stride 5
$PYTHON experiments/persistent_nuisance_v2/rerun_degenerate.py --study eps02 --source "$SOURCE" --scratch "$SCRATCH" --apply
$PYTHON figures/plot_persistent_nuisance_v2_final.py --study eps02
```

`--pilot` runs eight initialization/final jobs; `--aggregate-only` rebuilds
compact reports from cached jobs. The shared commands default to `--study eps02`;
the optional `--study v2` profile requires regenerating its excluded snapshots
and probe outputs before rendering or re-probing. All three manuscript PDF filenames are
intentionally shared and overwritten only by explicit figure generation.

## Campaign results and reproduction caveat

All 1,950 jobs completed. Independent validation rehashed all 1,950 cached
checkpoints against their canonical durability manifests, checked all 5,460
historical grouped-CV fits and single-CPU affinities 0–7, and verified the three
20,000-point simplex files. See `campaign_validation.json`. The cold eight-job
pilot took 39.147 seconds; the completed campaign took 2,824.177 seconds
(47m04s), reusing the pilot outputs. Pilot start through completion, including
intervening setup/restart time, was 3,077.232 seconds (51m17s). The campaign
exited 0 but emitted CPython multiprocessing semaphore-cleanup warnings after
finishing; all job outputs passed the independent coverage/hash audit.

Across 62,400,000 applicable test rows, maximum `|c[B]-rho|` is
**0.3578483565986783** and the row-weighted mean is **0.004923498773023599**.
By condition:

| Condition | Maximum | Mean | Jobs / test rows |
|---|---:|---:|---:|
| Trivial Quotient | 0.3578483565986783 | 0.003233172622654363 | 390 / 31,200,000 |
| Reward-State Quotient | 0.16693529679300134 | 0.006613824923392835 | 390 / 31,200,000 |
| Full-State Quotient | N/A | N/A | Not strongly lumpable |

The 1,170 saved-versus-CPU full-belief comparisons have median absolute error
difference **0.00008859958301854487**, but maximum **191.68815927288136**:
Full-State Quotient seed 47, step 19,922,944, archived error
**57.29502128497806** versus CPU **248.98318055785944**. Direct execution of
the original historical `probe_checkpoint` on the same SHA-256-verified
checkpoint exactly reproduces the campaign CPU error (absolute adapter versus
historical difference 0); see `reprobe_validation.json`. Both the recorded and
local JAX version are 0.11.1, and the shared committed probe/model/rollout
sources are unchanged from the v2 source revision. The archived execution
was not reproduced on its original accelerator. **The saved/CPU discrepancy's
cause remains unresolved**; historical CPU agreement does not establish
accelerator equivalence or explain the discrepancy.

Final Trivial Quotient full-belief means also differ (archived 0.1624748289,
CPU 0.1390076240). All raw values remain in the snapshots. The selective
reruns below change only flagged plotted values, not the original
measurements used for the saved/CPU audit. The final means for all targets
and controls in `reprobe_summary.json` are unchanged.

## Selective fresh-sample reruns

Original plotted on-policy errors are screened using **strictly `1-R² > 1`**:
archived full-belief curves and CPU rho, delta and applicable c[B]
measurements. Eight target/checkpoint pairs at three seed/checkpoint pairs
qualify. Each flagged score is
replaced by the **median over ten independent fresh fit/test rollout
samples** of the same SHA-256-verified checkpoint, keys
`split(fold_in(PRNGKey(seed), k))` for k = 1000–1009 (the original sample is
k = 2), with the same 60k/80k rows, 64-step warmup, embeddings and
unconstrained affine ridge 1e-6. Predictions are not clipped or projected.
`rerun_degenerate.py --apply` writes `degenerate_fit_reruns.json` (all ten
errors per target, diagnostics and runtime) and updates only the
`replaced_degenerate_fit` flags; raw arrays and metrics are unchanged. Reruns
were executed on macOS arm64 (JAX 0.11.1, NumPy 2.5.1), where the original-key
scores reproduce the Linux CPU campaign to within 2e-4 relative (for example
249.024 versus 248.983), so the outliers are not a platform artefact.

Here s = 19,922,944 environment steps; values are seed-level 1-R².

| Condition | Seed | Step | Target | Raw CPU | Fresh median | Fresh range | Fresh > 1 |
|---|---:|---:|---|---:|---:|---|---:|
| Trivial Quotient | 52 | s | rho | 2.075229 | 0.210676 | 0.193–8.988 | 2 |
| Trivial Quotient | 52 | s | delta | 10.616067 | 0.329024 | 0.268–17.865 | 2 |
| Trivial Quotient | 52 | s | c[B] | 1.878383 | 0.206727 | 0.190–8.667 | 2 |
| Full-State Quotient | 47 | s | belief | 248.983181 (archived 57.295021) | 0.156131 | 0.134–1.767 | 1 |
| Full-State Quotient | 47 | s | rho | 113.083168 | 0.371115 | 0.327–1.637 | 1 |
| Full-State Quotient | 47 | s | delta | 256.027697 | 0.144015 | 0.123–1.773 | 1 |
| Full-State Quotient | 51 | 0 | rho | 1.181723 | 0.361407 | 0.319–1.011 | 1 |
| Full-State Quotient | 51 | 0 | delta | 1.162284 | 0.166559 | 0.124–1.727 | 1 |

**Cause.** At these checkpoints the greedy policy selects one action in more
than 99.7% of steps (fit/test action counts: Full-State seed 47
46/64,421/45 and 106/85,812/98; Trivial seed 52 0/64,508/4 and 0/86,008/8;
Full-State seed 51 92/6/64,414 and 161/8/85,847). The previous action is a
network input, so test rows whose 32-step context contains a non-modal previous
action lie outside the fitting distribution and the nearly unregularized
probe extrapolates. Such rows number 109, 35 and 45 of 80,000 (20, 13 and 16
of 60,000 fit rows), carry 75.0–99.9% of squared error, and excluding them
gives errors of 0.112–0.389 (diagnostic only; not plotted). For Trivial seed
52 a single test row carries 90–97%.

**Selection caveat:** screening still uses held-out error retrospectively, and
flagged points are a ten-sample median while every other point is a single
sample. A fresh sample is not guaranteed to be ordinary: one or two of the
ten per checkpoint again exceed 1 for some target. A scratch control (not
archived) at the next checkpoint of each seed gave tight ten-sample
full-belief ranges of 0.130–0.135, 0.203–0.253 and 0.115–0.122. Near-tied
greedy choices can differ between machines, which would move the rare-action
rows and plausibly explains the archived/CPU gap; no accelerator rerun tested
this. Bootstrap bands retain the original 50,000 complete-seed procedure, now
using the eight rerun medians.
