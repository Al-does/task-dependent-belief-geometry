# Belief decoding within greedy-action classes (eps02 ladder)

Manuscript items covered by this record:

- Section 3.3 (`sec:reward-resolution`), the paragraph beginning "Part of
  these scores can be attributed to competent performance alone" (0.840 to
  0.951; 0.902 to 0.968; 0.875 to 0.798).
- Appendix "Belief decoding within greedy-action classes"
  (`app:within-class`): Table `tab:within-class` and every number in the
  appendix text.

Source paths are relative to **alex-rl-experiments**. Offline analysis on
frozen checkpoints; no retraining.

## Which result files the manuscript uses

| Manuscript item | Result files | Code | Where it lives |
| --- | --- | --- | --- |
| All of the above | `experiments/within_class_belief_probes_2026_11/results/ladder_eps02_within_class.json` (`aggregates` for the table; `runs[*].final` and `runs[*].matched_init` for per-class, head-blind and logit-only scores, class shares and controls); plotted as `ladder_eps02_within_class.{pdf,png}` beside it | `eps02.py`, `eps02_metrics.py`, `eps02_report.py` in the same folder, on top of `metrics.py`, `temp15.py` and `temp15_analyze.py` | Commit `c351a350` on branch `devin/1793991541-within-class-probes`, PR #262, merged to `main` at `6e7542fe`. |

The JSON records the source revision of the agents (`b3db18a1`, PR #234), the
analysis commit (`72712b53d7aca8628c1a7294a95d949b5ca1c8cf`), harness commit
(`9e1bff5516684ac64943bbbf59c00f0510057c95`), SHA-256 of every source file,
and for each run the run ID, checkpoint SHA-256 and B2 manifest key.

## Where each number comes from

- Table `tab:within-class`: `aggregates.{3,2}.within_class_eligible.metrics`
  for Full-State and Reward-State Quotient and
  `aggregates.1.all_seed_descriptive.metrics` for Trivial Quotient.
  "Matched init." and "Trained" are `within_matched_init` and
  `within_trained` for `b_t`, `rho_matched_init`/`rho` and
  `delta_matched_init`/`delta` for the scalars; "Trained − init." and its
  interval are `final_minus_matched_init`; "Between-class share" is
  `between_class_fraction`; "Seeds" is `positive_final_minus_matched_init`.
  The ρ and δ rows' differences, intervals and seed counts are in
  `results/ladder_eps02_within_class_scalar_contrasts.json`, written by
  `eps02_scalar_contrasts.py` with the same bootstrap as the stored
  aggregates (PR #270, `e15a1900`). It reproduces the stored full-belief
  contrast exactly. All means, differences and seed counts agree with the
  table. Four interval endpoints differ from the printed ones in the third
  decimal: Reward-State δ lower −0.099 (printed −0.100), Trivial ρ upper
  +0.069 (+0.068), Trivial δ [+0.019, +0.089] ([+0.018, +0.087]). The
  differences are the size of bootstrap Monte-Carlo noise; the printed
  intervals appear to come from a different random stream.
- Per-class scores (Noop, Tilt X, Tilt Y), the 62-dimensional projection
  (`head_blind`) and the three-logit probe (`logits`): means over the 15
  seeds of `runs[*].{final,matched_init}.metrics.{full_h,head_blind,logits}`.
- Class shares (60%/40%; 65%/17%/18%): `runs[*].final.test_counts`.
- Controls paragraph: `history_shuffle`, `random_input` and
  `label_permutation` metrics, trained and matched initialization. Over the
  three targets and three conditions the seed averages run from −0.024 to
  +0.046 and the largest single seed is +0.073, as stated. The statement
  holds for matched initialization only, and as an upper bound: one Trivial
  Quotient seed has a shuffled-history δ score of −0.108.
- Continuation to 4 billion steps: the three seed-42 runs of
  `belief_quotient_persistent_nuisance_eps02_jax_temp15_cont4b_2026_11` in the
  same JSON, compared with their seed-42 parents.
- "Re-evaluating the final Trivial Quotient checkpoints gave global scores
  0.02 higher": mean of `runs[*].final.archive_check.delta` over the Trivial
  Quotient runs (0.0235); the other two conditions differ by at most 7.5e-5.

## Protocol (manuscript)

- Agents: `variant_{1,2,3}_transformer` of
  `belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11`, seeds 42–56,
  step 0 and step 2,012,217,344.
- Probes: 60,000 fitting and 80,000 held-out rows under greedy action
  selection, 64-step warmup, ridge 1e-6, post-final-layer-normalization
  residual, streams `split(fold_in(PRNGKey(training_seed), 2))`.
- Matched initialization: the step-0 network of the same seed replays the
  trained policy's token and previous-action streams, so targets, classes and
  rows are identical.
- Intervals: 10,000 whole-seed bootstrap resamples, seed 20261118.

## Related work that must not replace this source

The same folder holds earlier within-class analyses on other agents (passive
token prediction, the MESS3 ladder, the v2 environment, own-trajectory
variants), and the study folders `within_class_drivers_2026_11` and
`within_class_exploration_sweep_2026_11` (PRs #229 and #230) sit beside it.
None of them is a manuscript source.
