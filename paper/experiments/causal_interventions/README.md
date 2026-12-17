# Manuscript interventions: source and checkpoint crosswalk

`main.tex` contains three steering studies. Each section below lists the
manuscript items it covers, the result files behind them, the code, and the
commit and pull request that carry them. Source paths are relative to
**alex-rl-experiments**; every source listed here is on its `main` (checked at
`fa3a300a`).

## Activation steering: Belief-Quotient Ladder

Manuscript items covered by this record:

- Body subsection "Steering beliefs redirects behavior" (`sec:belief-steering`).
- Appendix "Belief steering in the Belief-Quotient Ladder"
  (`app:ladder-steering`): Tables `tab:ladder-steering-final` and
  `tab:ladder-steering-sites`.

Offline analyses on frozen checkpoints; no retraining. Everything is in
`experiments/belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11/`.

### Which result files the manuscript uses

| Manuscript item | Result files | Code | Where it lives |
| --- | --- | --- | --- |
| Body numbers; "Agent" columns of `tab:ladder-steering-final`; all of `tab:ladder-steering-sites`; per-seed ranges, shift norms, norm-matched δ and decoder-orthogonal control in the appendix text | `results/belief_steering_summary.{json,md}` (mean and sd across training seeds); per-seed `variant_{1,2,3}_transformer/results/belief_steering_v2_seed{42..56}_stable.json` | `belief_steering.py` (adapter over the driver in `belief_quotient_persistent_nuisance_v2_jax_temp15_2026_11/`), `steering_summary.py`; the runs record experiment revision `51abfea4cb5de101db4f92235f2104dabbc03782` | Commit `45517b13a67d746048a002f9db52ea55a654b219`, PR #239, merged to `main` at `68acdb6c`. |
| "Reference" columns of `tab:ladder-steering-final` and the reference values quoted in the text | `results/belief_steering_reference.json` | `steering_reference.py` (exact filter in closed loop on the full belief simplex, N=100, γ=0.995, 256 episodes) | Same commit and PR. |

### Protocol (manuscript)

- Policies: `variant_{1,2,3}_transformer`, training seeds 42–56 (PR #234),
  `step_2012217344.npz`; each compact report records the checkpoint SHA-256
  and B2 manifest key. Full per-seed payloads are on B2 (URI and SHA-256 in
  each compact report).
- Fit/test seeds 42/43, 12,000 retained greedy steps, 8-step warmup
  exclusion; tuning seed 1042 (16 episodes); confirmation seed 2042 (32
  episodes, all steps counted).
- The manuscript converts the summary's across-seed sd to standard errors
  (sd/√15).

### Related work that must not replace these sources

- The single-write pulse tables in the same summary files (pulse seed 3042,
  pulse times 256/512/768, 128 lags). The manuscript does not report them.
- The five-seed MESS3 ladder results (PR #192, revision
  `9142bdfc0b417d8559d6cd23f072464130c7e478`) and the one-seed results in the
  environment where state 3 always emits C (PR #224, revision
  `41d8a3aca4ad9030d6a2236e33e995dd39fa1ee6`). Both are on `main` but are not
  manuscript sources.

### Limits to keep in the text

- The Reward-State Quotient δ null is small but not zero in the 15-seed
  agents (under 1% of actions at λ = 1), and δ is decoded there at R² 0.78,
  not 0.97. The per-site δ row for that agent is omitted because no strength
  lowered occupancy.
- Scaling the δ shift to the ρ shift's norm needs λ ≈ 6–45 and does change
  behavior; the supported claim is insensitivity to valid belief changes.
- Full-State δ steering is weaker than the exact-filter reference (0.19
  against 0.07–0.10), and with state 3 emitting A/B the reference predicts a
  small δ point effect under Reward-State control that the agents do not show.
- Four of the 15 Trivial Quotient seeds collapse under the ρ flip; do not
  write that the Trivial agents ignore both coordinates.
- The exact-filter references are numerical near-optimal policies, not
  certified optima.

## Moving-reward zero-shot transfer: Joint Reward

Manuscript items covered by this record:

- Body subsection "Zero-shot transfer via belief steering"
  (`sec:moving-reward-steering`).
- Appendix `app:moving-reward-steering`: Tables `tab:moving-action-map`,
  `tab:moving-steering-agents`, and `tab:moving-steering-sites`.

Everything is in
`experiments/two_factor_coupled_moving_reward_steering_v2_jax_2026_11/`.

### Which result files the manuscript uses

| Manuscript item | Result files | Code | Where it lives |
| --- | --- | --- | --- |
| Body numbers; reward, λ and random-direction columns of `tab:moving-steering-agents`; reward columns of `tab:moving-steering-sites`; per-phase rewards, agreement with the action map, tuning-episode and next-step-map numbers | `results/summary_eps02.json` (key `rewards.moving`) and the 15 reports `results/eps02_ctx32_2026_11__reward_both__seed{42..56}.json`; `findings.md` | `steering.py` (imports the model, maps and update rule from `experiments/two_factor_moved_reward_steering_v2_jax_2026_11/steering.py`), `summarize.py` | Commit `3504bfb72455a411b725ef368a18ff892760555f`, PR #240, merged to `main` at `1d56870b`. Its stack landed first: PR #226 (`a9be271f`), PR #228 (`af075bc7`), PR #233 (`67594afc`). |
| "Probe R²" columns of both tables | `results/eps02_probe_r2.json` | `probe_r2.py` (same fit rollout as the steering maps, 80,000 held-out rows at seed 43) | Same commit and PR. |
| `tab:moving-action-map` | `results/moving_action_map.json`: the action the long-run map assigns to each factor at known states, with step ranges, ties and switch steps. It agrees with every entry of the table | `action_map_table.py`, which calls `steering.q_tables("moving", "discounted")`; `tests/test_moving_action_map_table.py` | PR #269, merged to `main` at `35745b80`. |

### Protocol (manuscript)

- Policies: Joint Reward (`reward_both_transformer`) agents of
  `reward_factors_persistent_nuisance_eps02_jax_temp15_ctx32_2026_11`
  (PR #234), seeds 42–56, final checkpoints `step_2012217344.npz`, greedy,
  never retrained. Run IDs and checkpoint SHA-256 are recorded in each report
  (`source.run_id`, `checkpoint_sha256`).
- Moving reward: factor 1 pays for state 3; factor 2 pays for state 3 in steps
  0–255 and 512–767 and for states 1/2 in steps 256–511 and 768–1023.
  Long-run map is finite-horizon QMDP over the 1,024-step episode, γ=0.99
  (`discounted` in the reports; `myopic` is the next-step map). Only factor 2
  is steered; the controller knows the step, the agents do not.
- Fit seed 42, 60,000 rows, 64 warmup steps dropped; tuning seed 1042 (64
  episodes, block 4, smallest strength maximizing moving reward); confirmation
  seed 2042 (256 episodes, five sites, all steps counted). Implementation
  labels `marginal`/`joint` are the manuscript's factored/joint targets.
- Reports record `experiment.dirty = true` on `569c2183`; `steering.py` is
  committed unchanged from the run.
- PR #263 (`2ba59b85`) makes `source_runs()` skip the steering-report folders
  that PR #239 added beside the training runs. It does not change which
  training runs are discovered.

### Related work that must not replace these sources

- The XOR task in the same reports (`rewards.xor`) and the XOR study on four
  agents of the earlier environment.
- The moving-reward runs on the PR #225 and PR #231 agents (`summary.json`,
  `ctx32*` reports in the same folder): earlier environment, not the
  manuscript's.

Limits to keep in the text: the controller is given the transition model and
the moving reward, and λ was tuned on the moving reward from separate
episodes; the agents receive nothing new. The exact-belief reference is QMDP,
not a POMDP optimum.

## Twin belief steering: RockSample

Manuscript items covered by this record:

- Body Section "Steering one rock's belief redirects sampling"
  (`sec:rocksample-steering`) and panel (c) of Figure `fig:rocksample`.
- Appendix `app:rocksample-steering`: Tables
  `tab:rocksample-steering-variations` and `tab:rocksample-steering-readout`,
  and the paragraph "Testing persistence of sampling intentions after belief
  edits".
- Appendix `app:rocksample-pc-diag`: Tables `tab:rocksample-twin-svd` and
  `tab:rocksample-global-pca`.

Everything is in `experiments/rocksample_jax_2026_10/` in
`alex-rl-experiments`, on the three upper-plateau r7 agents (see
[the RockSample record](../rocksample_PPO/README.md) for the training recipe).
All runs are inference only on frozen checkpoints.

| Agent | Source run / seed index | 330M continuation run |
| --- | --- | --- |
| 0 | `20261002T191712Z-7f1dc1ef` / 3 | `20261110T235416Z-931174c0` |
| 1 | `20261002T182024Z-ad0c3a34` / 2 | `20261110T235431Z-59f64085` |
| 2 | `20261002T191712Z-7f1dc1ef` / 2 | `20261110T235635Z-a5eedf09` |

Checkpoint SHA-256, agents 0, 1, 2:

- Update 29: `230f733d4c02a4ae80aa065f25aab15f8f2fc9d8b21c1431bcf50c7a928d08a7`,
  `be500783921a4b6072456d2c5ce3ea6fb83b46c7d37e9e6c99b2475f21c6caf1`,
  `0caa851d001bd6af26353e0905cf17b6fba70dd3d4065869df3b98db93a4a8a0`.
- Update 316: `fa10f7c985211d3e634311ecb337dc8f765d099eb45a3059da09511a37293c8d`,
  `c785ae86b48860d7133de8eb85c6cc2a757047f6969b3208c143021b2a81c5a9`,
  `813a5218bef4a83cf5c89f2fbece3f7044cfdabe489aac293e6fd80596574108`.

The same hashes are in each report. Update 29 is the manuscript's
30,408,704-step final checkpoint. Update 316 (331,350,016 steps) comes from
`ppo_bmax_r7_cont330m`, which resumes each final trainer state with unchanged
hyperparameters; `belief_steering_continuation.py` verifies the source mapping,
size, and SHA-256 before loading.

### Which result files the manuscript uses

Four sets of result files feed the manuscript. All are on `main` of
`alex-rl-experiments` (state checked at `origin/main` = `fa3a300a`).

| Manuscript item | Result files | Code | Where it lives |
| --- | --- | --- | --- |
| Twin steering, matched random direction, site rows, direction-count ("Rank") rows, and strength rows of `tab:rocksample-steering-variations`; intact, twin, and matched-random rows of `tab:rocksample-steering-readout`; the twin numbers in the body | `results/belief_steering_cf_fullrank_r7_20261213/agent{0,1,2}_update{29,316}.json` | `belief_steering_cf_fullrank_confirm.py` on top of `belief_steering_cf.py`; reports record revision `708c66f8920d6fa5411c2c430935371288413239` | Results commit `c24736a2`, PR #260, merged into the PR #223 branch; PR #223 merged to `main` at `df448fc3`. |
| Forward-model (Haufe) row of both tables; the body's 4.1%, 67.3%, 0.05, and 1.09; the edit sizes 41.2 and 20.8 | `results/belief_steering_r7_haufe_bayes_flip_20261213/confirm_agent{0,1,2}_update{29,316}.json`, variant `bayes_clamp_nuisance_prob_cal_block1_lam1.5`; selection in `selection_summary.json` | `belief_steering_haufe_flip.py`, `belief_steering_haufe_flip_report.py` | Commit `84f6575e`, PR #261, merged to `main` at `fbeb6dec`. Reports record revision `b99da276`, the base commit: the driver was not yet committed when they were written. |
| Panel (c) of Figure `fig:rocksample` | `results/belief_steering_r7_twin_20261112/agent{0,1,2}_update29.json`, variant `steer_rank128` | `belief_steering_cf_confirm.py`; reports record revision `372b3f886ad4b69e1fcdfb15f6d9350ec4a90568`; figure script `figures/plot_rocksample_belief_steering.py` | On `main` (via PR #261's merge of the PR #205/#222 stack). |
| "Testing persistence of sampling intentions": next-rock readout accuracies, the unsteered 40% and 3%, and the final-activation replacement (0.7%, 0.3%, over 99%) | `results/belief_steering_r7_intention_20261112/` (`agent*.json`, `tables.md`, `findings.md`) | `belief_steering_intention.py`; revision `90b4c1af96e63b88b1bde76254aede7bb2139515` | PR #223, merged to `main` at `df448fc3`. |
| Same paragraph: readout under steering (3%, 41%) and late switch-on (14%, 44%, 1.4%, 10%) | `results/belief_steering_cf_fullrank_r7_20261213/intention_agent{0,1,2}_update{29,316}.json` (`decode_steer.final_norm.says_target`; `relative` leads 0 and 8) | `belief_steering_fullrank_intention.py`; revision `708c66f8` | Same as the first row. |
| All numbers and both tables of `app:rocksample-pc-diag` | `results/pc_diagnostic_r7_20261213/results.json` (one record per agent and checkpoint) | `pc_diagnostic.py` (committed at `708c66f8`; the JSON records no code revision). `results/pc_diagnostic_r7_20261213/rerun_check.json` (PR #271, `fa3a300a`) records an unmodified rerun at `fec2184d`: maximum absolute difference 3.5e-6, every manuscript number unchanged at printed precision | Same as the first row. |

The panel (c) data and the table come from two runs of the same unrestricted
twin map on the same seeds; their pooled rates agree to three decimals.

### Twin steering protocol (manuscript)

- Twin: same positions and actions, Good/Bad sensor symbol exchanged on every
  Check of the steered rock. Fit rows: decisions after the rock's first Check
  and before it is sampled, latest-position residual.
- Map: one least-squares affine map from the activation to the displacement
  towards the other pair member, fitted on originals and twins together.
- Steering: add 1.25 times the predicted displacement, **without any
  restriction to a subspace**, after block 1, at every decision until the rock
  is sampled. Actions are sampled. In the result files this is variant `steer`
  with `protocol.rank = 128`.
- Rows of `tab:rocksample-steering-variations` and their variants: Intact
  policy `intact`; Uniform random actions `random`; Twin steering `steer`;
  Matched random direction `control` (same norm as the twin edit, random
  direction orthogonal to the probe); After block 2 / block 3 / final norm
  `steer_block2`, `steer_block3`, `steer_final_norm`; Rank 1, 2, 4, 8
  `steer_rank{1,2,4,8}` (displacement projected on that many leading right
  singular vectors of the twin differences); λ rows `steer_strength{0.5,0.75,1.0,1.5}`.
- `tab:rocksample-steering-readout`: `readout_target` (final-layer affine
  probe for the steered rock, averaged over decisions before it is sampled),
  averaged over the 21 agent-rock cells of each direction; `exit` and
  `checks`, averaged over all 42 agent-rock-direction cells.
- Site (block 1) and strength (1.25) were selected on fit seed 41101 and
  rollout seed 61307 (512 episodes each) under the earlier four-direction
  protocol and were not re-selected. Confirmation refits on seed 77003 (512
  episodes) and evaluates seed 88019 (1,024 episodes per rock, direction, and
  condition).
- Intervals are Wilson 95% over pooled episodes; they do not reflect
  training-seed uncertainty.

### Forward-model (Haufe) control (manuscript)

- Rule (`bayes_clamp`): Eq. `eq:belief-intervention` with the affine probe at
  the site as decoder, the nuisance-controlled regression encoder rescaled so
  that each row changes only its own decoded coordinate (`nuisance_prob_cal`),
  and target `1 - m_i`. `m_i` is the exact Bayes marginal updated online from
  the rover's positions, actions, and sensor symbols in the steered rollout
  (`update_marginals_jax`); hidden rock quality never enters.
- Selection: fit seed 41101, rollout seed 61307, 512 episodes; four sites times
  seven strengths (0.5, 0.75, 1, 1.25, 1.5, 2, 3); score
  `(Bad→Good - Good→Bad) - max(0, intact other Good - steered other Good)`,
  pooled over rocks and agents per checkpoint. Selected: block 1, λ = 1.5 at
  both checkpoints.
- Confirmation: fit seed 77003, rollout seed 88019, 1,024 episodes per cell.
  The twin and intact conditions rerun there match the twin reports to within
  0.0011 per pooled rate.
- The manuscript does not report this run's other variants (`bayes_add`, the
  plain and uncalibrated encoders, other sites and strengths) or its
  random-direction control, whose edits end up larger than the edit they are
  matched to.

### Intention paragraph

- Next-rock readout: least squares on one-hot labels (seven rocks and "none"),
  fitted on the seed-77003 episodes and tested on seed 79031 (512 episodes
  each); accuracies are means over the three agents for decisions at least two
  steps before the Sample.
- Onset rollouts: seed 90217, 1,024 episodes per rock and direction, sharing
  every random draw with the intact rollout. "Final activation of the twin" is
  the `all_tokens` mode at relative lead 0 (153/21,049 at 30M, 61/21,214 at
  330M) from the four-direction intention study. Late switch-on of block-1
  steering uses the unrestricted map (2,926/21,049 and 233/16,808 at 30M;
  9,382/21,214 and 1,635/15,970 at 330M, for leads 0 and 8).
- Readout under steering: 256 traced episodes per cell, final-norm readout,
  30M values, unrestricted map. The unsteered comparison values (40%, 3%) are
  from the four-direction intention study.

### Diagnostics subsection

- `pc_diagnostic.py` fits on seed 77003 and scores on seed 79031 (512 episodes
  each) at four sites. Manuscript values are means over the three agents, and
  over the seven rocks where a quantity is per rock, separately at each
  checkpoint.
- Keys used: `global_pca.<site>.topk_metrics`, `.pc_individual`, and
  `.overlap_table.{plain_enc,nuis_enc,twin1,twin4}`;
  `per_rock[*].sites.<site>` (`cum_var_all_1_2_4_8`, `eff_rank_all`,
  `cos_check_vs_noncheck_mean`, `r2_delta_V_from_sv`,
  `r2_delta_logits_from_sv`, `svs`, `value_head_frac_in_U4`,
  `policy_head_overlap_U4`); `cross_rock_overlap`.
- `plain_enc` is the regression without the additional regressors; `nuis_enc`
  is the regression with them, before the rescaling used for steering.
- No tables file was generated; the two manuscript tables were computed from
  `results.json`.

### Related work that must not replace these sources

- `results/belief_steering_r7_twin_20261112/tables.md` and `findings.md`: the
  earlier frozen protocol that projected the displacement on four directions.
  The manuscript uses this directory only for panel (c), through its
  `steer_rank128` variant.
- `legacy_clamp` in the twin reports: the forward-model control of earlier
  drafts (fixed target 0 or 1, λ = 1, not tuned). Superseded by `bayes_clamp`.
- `belief_steering_r7_haufe_flip_20261213/`: a rule that flipped the
  probability decoded at the site instead of `1 - m_i`. Superseded and never
  committed.
- `results/belief_steering_r7_20261110*`,
  `belief_steering_r7_cont330m_20261111_comparison`, and
  `belief_steering_r7_greedy_decoders_20261111`: earlier probe-direction
  studies (PR #205) with different seeds and success criteria.
- `belief_quotient_twin_steering_2026_11` and
  `reward_factors_twin_steering_2026_11` (branch
  `devin/1795127017-twin-steering`, `22bb2793`, PR #265): a three-seed twin-steering
  pilot on the Belief-Quotient Ladder and XOR transfer. Not in the manuscript.
- The per-rock steerability correlations of the intention study
  (`steerability_rows.json`) are no longer cited in the manuscript.
