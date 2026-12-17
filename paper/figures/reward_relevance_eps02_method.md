# Reward Relevance: emission epsilon 0.02

Output: `reward_relevance_probe_error_shorter.pdf`.
Generate with `python figures/plot_persistent_nuisance_v2_final.py --study eps02 --figure reward`.

Inputs: `experiments/persistent_nuisance_eps02/reward_factors_trajectories.json`
and `reward_factors_reprobes.json`. Source experiment PR #234 revision
`b3db18a1`; only the Joint Reward and Marginal Reward transformer leaves,
15 seeds 42–56 each. The seed-42-only continuation study is excluded. The
factor emission matrix has state-3 row `[0.01,0.01,0.98]`; factor dynamics,
training temperature 1.5, exploration epsilon 0, entropy coefficient 0 and
2B target budget otherwise match v2. No analytic optimum is asserted.

Main F1/F2 curves use **archived** held-out `1-R²` on pre-final-layer-normalization
residuals (60k/80k greedy fit/test rows, 64-step warmup, affine ridge 1e-6).
All 102 shared checkpoints are included, from initialization through
2,012,217,344 environment steps, at realized 19,922,944-step increments.
No F1/F2 value exceeds 1, so none is altered by the selective fresh-sample
rerun rule used for eight ladder targets. The complete replacement table,
diagnosis and retrospective-selection caveat are in
`experiments/persistent_nuisance_eps02/reprobe_method.md`. Provisional on-policy
CV replacements were discarded; these curves and their controls are unchanged.

Frozen shuffle and random-input controls use 26 checkpoints: indices 0–4,
every fifth, and final 101. Highest-precision CPU replay preserves original
unmodified exact F1/F2 targets, independent 20k/20k streams, and the 128-step
effective-lookback mask. The historical five-whole-episode-fold SVD cutoff CV
and original fitting/randomization seed offsets are unchanged. Full details
are in `experiments/persistent_nuisance_eps02/reprobe_method.md`.

Arithmetic means of seed-level errors and pointwise 95% bands use 50,000
complete-seed bootstrap replicates, seed 20260921. The axes of deep-beliefs PR #22 are retained:
log error range 0.02–1.5 and symlog environment steps including zero. Physical
size remains 396.16845703125 × 156.97012329101562 pt, with embedded
TrueType/Type 42 fonts.

- **(a)** Environment schematic drawn by `factor_schematic()` from constants in
  the plotting script, not from run data. It occupies the left 31% of the
  figure: two boxes in the factor colors, each holding the three-state graph
  of the ladder schematic with state 3 shaded, exchange a token and an action
  with one agent box; the table gives the per-step reward for occupying state
  3 of each factor (Joint Reward +1/+1, Marginal Reward +1/0), matching
  manuscript Appendix E. Transition, emission and tilt values are not
  repeated; they are those of the ladder schematic under Full-State Quotient.
- **(b), (c)** The Joint Reward and Marginal Reward axes are narrowed from 41%
  to 27.5% of the figure width and heightened from 49% to 60% of its height.
  The clipped control insets move from above the axes to the unused lower
  left of each, as in the ladder figure, clear of the factor curves; condition
  titles are centered and bold, and the legend is centered under the two axes.
Original v2 data and method notes are excluded from this branch. Decoding is a descriptive
accessibility measurement, distinct from saved greedy task reward.
