# Passive Token Prediction

## Question and comparison

Does reward-only training make Bayesian belief geometry as linearly accessible
as direct next-token supervision? This experiment compares **PPO** with
**supervised cross-entropy (CE)** on the same passive three-state hidden Markov
process. Both agents must predict the next token from a short observation
history. PPO learns from a binary correctness reward; CE learns directly from
the identity of the next token. Neither receives latent-state or belief targets
during network training.

The manuscript comparison contains one run per objective, both using the same
seed, transformer architecture, and token-output head. It is a single-seed case
study, not an estimate of variation across training seeds. Other arms in the
source campaign are outside this comparison. In particular, supervised CE is
not the source campaign's PPO-plus-auxiliary-prediction arm.

**Status:** the paired runs exist and supply both manuscript figures
(`fig:token-simplex` and `fig:token-overview`). The exact runs, files and
hashes are in [`figure_summary.json`](figure_summary.json), written by
`figures/plot_passive_token_prediction.py`:

| | Cross-entropy | PPO |
|---|---|---|
| Run ID | `mess3_token_guess_cycle_2-supervised_ce-seed45-2p5m-ppomatch` | `mess3_token_guess_cycle_2-ppo-seed45-2p5m` |
| Seed | 45 | 45 |
| Commit recorded in `run_manifest.json` | `ec46f846b066ce956fbaf7d528d1e207069d64fe` | `cf7596050c36b5f662b913ec8f92e8a04739bd0d` |
| Plotted checkpoint (last at or below 662,029 tokens) | 626,197 | 662,029 |
| Held-out belief R² there (0.9714 at initialization for both) | 0.9963 | 0.9965 |

Result files (curves, manifests, resolved recipes and the simplex images the
figure embeds) are on `alex-rl-experiments` `main` since PR #165 (`bd9578ef`).
The cross-entropy recipe is on `main` since PR #163 (`b7140a87`). Each run's
`resolved_recipe.json` records what was used, and the two agree with the
manuscript: Adam learning rate 1e-4, batch 32,768, minibatch 4,096, six
epochs, γ = λ = 0, value-loss coefficient 0.5 for PPO.

The two commits the manifests record are on side branches without a pull
request and are not on `main`. `devin/sce-fixed-runner-0p66m` (cross-entropy)
adds environment-variable overrides for probe size, checkpoint frequency and
minibatch size to `shared.py`. `devin/lr1e3-supervised-ce` (PPO) carries a
`shared.py` that sets the supervised learning rate to 1e-3; the manuscript's
cross-entropy run did not use it, so that branch must not be merged as it is.
Both runs continue to about 2.5 million tokens; the figures stop at the
cutoff above. The manuscript reports no numbers and shows no shuffled
or random-input controls for this experiment.

The sections below were written before the runs and keep their planning
language ("planned", "pending"). Where they differ from `figure_summary.json`
or the run manifests, those are authoritative.

## Source of the experiment

The implementation lives in `alex-rl-experiments` under
`experiments/mess3_token_guess_cycle_2/`:

| Source | Role |
|---|---|
| `ppo/experiment.py` | Reward-only PPO entry point |
| `supervised_ce/experiment.py` | Pure next-token CE entry point, introduced by [PR #163](https://github.com/Al-does/alex-rl-experiments/pull/163) |
| `shared.py` | Environment, objective selection, optimizer settings, checkpoint schedule, and CE target alignment |
| `model.py` | Shared strict-window transformer |
| `task.py` | Passive dynamics and binary next-token correctness reward |
| `analysis.py` | Checkpoint probes, held-out metrics, and existing simplex plots |
| `experiments/mess3_belief_geometry_2026_07/probe.py` | Shared rollout and delay-aware Bayesian-target adapters |

The passive transition/emission model is supplied by the sibling `rl-harness`
library in `envs/mess3/model.py`; generic filtering, sampling, and affine
regression live in `envs/hmm/` and `analysis/`.

This description was checked against PR #163 at
`ccaa23d95ce18b0364bd36951c4048c6b5cee757`, the local experiment checkout at
`2e2b140285102406f95a6cb8df7edfe84837057b`, and the local harness at
`a0f669e4930c886edff276808c478314e4071044`. These identify the sources inspected
when the description was written; the revisions the runs used are in the
table above.

## Passive process and prediction timing

The latent states are **1, 2, and 3**, and the observation tokens are **A, B,
and C**. With rows indexing the current state, the transition matrix is

```text
T = [[0.90, 0.05, 0.05],
     [0.05, 0.90, 0.05],
     [0.05, 0.05, 0.90]]
```

The emission matrix has state rows and token columns:

```text
E = [[0.850, 0.075, 0.075],
     [0.075, 0.850, 0.075],
     [0.075, 0.075, 0.850]]
```

The initial state distribution is uniform, which is also stationary. Episodes
contain 512 decisions; the first episode length is randomized independently
across environments to avoid synchronized resets.

The recipe uses a one-step observation delay. Let `X_t` be the token emitted
by latent state `S_t`. At decision `t`, the agent has seen `X_0, ..., X_(t-1)`
and guesses `X_t`. The subsequent environment step reveals that token and
returns reward 1 for a correct guess and 0 otherwise. At reset the observation
is an all-zero token vector, since no token has yet been revealed. Thereafter
the network receives a three-dimensional one-hot token, with no action,
reward, latent state, or belief appended to its input. Actions do not affect
transitions or emissions, so the process distribution is independent of the
learned policy.

The probe target is the **decision-time predictive state belief**
`b_t = P(S_t | X_0, ..., X_(t-1))`, not the posterior over the state that emitted
the last visible token. Starting from the uniform prior, the row-vector update
is

```text
b_(t+1) = b_t diag(E[:, X_t]) T / (b_t E[:, X_t]).
```

The next-token distribution is `b_t E`. The exact filter uses all observations
since reset, whereas the transformer sees at most the most recent 10. Beliefs
condition on tokens, not correctness rewards, and are used only in analysis.

## Shared network and optimization

The source model follows the small transformer architecture used for belief
geometry in next-token prediction:

| Setting | Value |
|---|---|
| Input embedding | Bias-free linear map from 3 token coordinates to width 64 |
| Context | Strict, right-aligned 10-observation window |
| Position encoding | Learned absolute positions within that window |
| Transformer blocks | 4, each pre-LayerNorm with residual connections |
| Attention | 1 causal head per block; query/key/value width 8 |
| Feed-forward sublayer | Width 256, ReLU |
| Readout representation | Most recent position, after final LayerNorm, width 64 |
| Token/policy head | Linear 64-to-3 logits |
| Value head | Linear 64-to-1; trained only for PPO |
| Learner sequence chunk length | 32; this does not enlarge the 10-observation receptive field |
| Optimizer | Adam, learning rate 0.0001 |
| Configured batch size | 32,768 sampled steps per learner |
| Minibatch size | 4,096 |
| Epochs | 6 per collected batch, with batch shuffling |

The same seed does not by itself establish byte-identical training trajectories:
the arms use different sampling modes. The passive process nevertheless has the
same distribution in both arms.

### PPO: correctness reward only

PPO uses a clipped policy-gradient objective with clipping parameter 0.2 and
a scalar value loss with coefficient 0.5. Both the discount factor and GAE
parameter are zero: the learning signal concerns the current guess, rather than
future rewards. There is no entropy bonus, KL penalty, auxiliary token loss,
or belief loss. The value target is derived from the same correctness reward;
“reward-only” does not mean that the critic is removed. Training uses truncated
episode batches.

### CE: direct token supervision only

`SupervisedCrossEntropyLearner` subclasses RLlib's generic `TorchLearner`, not
its PPO learner. It applies categorical cross-entropy directly to the shared
three-logit output, pairing logits at a decision with the token in the next
observation. Both adjacent positions must be valid under the loss mask and the
next token must be populated. The final position of each learner sequence has
no shifted target and is omitted; padding is not a training label.

There is no policy-gradient, reward, advantage, value, entropy, or KL term in
the CE loss. The actor-critic module class is retained for architectural
consistency, but critic use and GAE are disabled and the value-loss coefficient
is zero. CE uses complete-episode collection with
`FreshEpisodeSingleAgentEnvRunner`, which avoids repeatedly reseeding finite
environments when collecting successive batches.

## Training steps and token accounting

The planned comparison runs from initialization to approximately **0.66 million
sampled environment steps**. Each environment step reveals one new token and
scores one prediction, so this axis also counts newly revealed training-stream
tokens. It does **not** count all token positions processed by the optimizer:
the overlapping 10-observation contexts and six epochs reuse data. CE also
excludes sequence-boundary positions without valid shifted labels. Thus equal
sampled-token exposure is not a claim of equal valid loss terms, optimizer
updates, FLOPs, or wall-clock time.

Use the actual `agent_steps` values in `checkpoint_probe_curve.json`, sourced
from RLlib's `env_runners/num_env_steps_sampled_lifetime`. Do not derive the axis
from checkpoint indices, nominal batch sizes, or directory names. The recipe's
full default budget is 2.5 million steps; the shortened campaign uses a nominal
700,000-step stopping threshold, checkpoints every 10 iterations, and a final
checkpoint. Sampling can overshoot the threshold, especially for CE's
complete-episode batches.

**Endpoint check still needed:** the inspected PPO archive contains a checkpoint
at 662,029 steps, whereas the PR's CE directory labeled `0p66m` contains only
initialization and a final checkpoint at **785,941** steps (iteration 5). These
are not matched 0.66-million-step endpoints. Await the intended final artifacts
before selecting the paper's comparison checkpoints. Do not relabel the CE
endpoint, invent intermediate measurements, or interpolate a new checkpoint.

## Belief-probe protocol

At initialization and each retained checkpoint, freeze the network and collect
independent fitting and test trajectories using greedy action selection. Since
the task is passive, action choice cannot change the observation distribution.
The default full analysis uses 16 vectorized environments, 60,000 retained
fitting rows, and 80,000 retained held-out rows. Model context and exact filtering
start at reset; the first 64 steps of each episode are excluded from the probe
data. Fit and test use distinct deterministic random streams.

Fit a separate affine map from the 64-dimensional post-final-LayerNorm
representation to the three belief coordinates at each checkpoint. The ridge
penalty is `1e-6`, with an unpenalized intercept. Score raw predictions on the
held-out set using global multivariate

```text
R² = 1 - sum_i ||predicted_b_i - b_i||² / sum_i ||b_i - mean_test(b)||².
```

The denominator uses the held-out coordinate-wise mean. R² can be negative;
do not truncate it to zero. Targets are independently reconstructed from public
transition/token diagnostics and checked against `belief_current` to tolerance
`1e-10`. The existing pipeline also reports absolute MSE, target variance,
two-token-branch-normalized error, and greedy token accuracy. Task accuracy and
belief R² are distinct quantities.

Existing MSE intervals use 1,000 environment-episode cluster-bootstrap resamples
with the fitted probe held fixed. They do not quantify variation across training
seeds and are not automatically intervals for R² or the PPO-minus-CE difference.

### Controls and their interpretation

The requested plot will include **shuffled** and **random probe-input** controls
alongside both agents. Preserve the fit/test separation and record precisely
what is changed: shuffling activation rows relative to beliefs, shuffling token
histories and recomputing activations, and replacing probe features by random
vectors are different controls. The final control artifacts must specify the
shuffle unit, random-input distribution, whether probes are refitted, sample
counts, and repetitions. These details remain pending rather than being inferred
from the pilot description.

The checked-in checkpoint analysis already implements a different control: it
refits the affine probe after permuting **training belief labels**, evaluates
against unpermuted held-out labels, and reports null MSE on subsets capped at
4,096 fitting and 4,096 test rows. This is not a saved shuffled-input or
random-input R² curve and must not be labeled as one. Initialization is also a
separate baseline, not a random-input control.

Low held-out scores after breaking input–target correspondence would support
the probe's sensitivity to meaningful alignment, rather than a fit obtainable
from arbitrary inputs. They do not prove causal use of the decoded belief or
uniquely identify Bayesian inference inside the network. Input-history
perturbations can change the input distribution, and near-zero R² is an
empirical outcome to check, not a constraint to impose.

## Planned manuscript figures

### 1. Belief decodability across training

Reserved figure: `figures/passive_token_prediction_belief_r2.pdf`.

- One chart overlays PPO and CE held-out belief R² from the actual zero-step
  initialization through the selected endpoint near 0.66 million sampled tokens.
- Use the horizontal label **Training tokens sampled (environment steps)** and
  actual checkpoint counts; distinguish both objectives and their shuffled and
  random-input controls with a clear legend.
- Mark measured checkpoints; connecting lines are visual guides, not additional
  observations. Do not manufacture error bands for this single-seed comparison.
- Confirm endpoint comparability and the final control protocol before replacing
  the manuscript placeholder.

### 2. Final-checkpoint belief geometry

Reserved figure: `figures/passive_token_prediction_belief_simplex.pdf`.

- Three side-by-side panels, in order: **Bayesian target**, **CE decoded**,
  **PPO decoded**.
- Use matched held-out histories, a common point subset, identical simplex
  coordinates and limits, and target-derived colors shared across all panels.
  Vertices are labeled **1, 2, 3**.
- Select checkpoints by the agreed exposure cutoff, not by maximizing probe R²;
  record each actual step count. No final checkpoint at exactly 0.66 million
  steps is asserted until the artifacts establish it.
- Prefer raw affine predictions, retaining points outside the simplex and
  reporting their frequency. The source plotter currently clips negative
  coordinates and renormalizes for display only; disclose that transformation
  if those plots are reused. Quantitative R² always uses raw predictions.
- Save as PDF at the manuscript's actual column width; rasterize only the dense
  point-cloud artists so labels remain vector text. Commit the generating script
  when the final figure is added.

## Interpretation to finalize with the results

If PPO and CE exhibit similarly high held-out R² while the input controls do
not, the narrow conclusion is that correctness-reward training can make the
predictive state belief about as linearly accessible as token supervision in
this passive, short-context, single-seed comparison. This would not show equal
sample efficiency at unmatched endpoints, statistical equivalence across seeds,
equal probability calibration, or causal use of the decoded coordinates. PPO
optimizes correct guesses, while CE is a proper scoring objective for the full
next-token distribution; those objectives need not learn identical output
probabilities even when their hidden representations decode similarly well.
