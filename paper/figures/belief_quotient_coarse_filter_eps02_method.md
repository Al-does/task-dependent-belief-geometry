# Full belief versus exact quotient: emission epsilon 0.02

Output: `belief_quotient_coarse_filter_combined.pdf`.
Generate with `python figures/combine_belief_quotient_coarse_filter.py --study eps02`
or `python figures/plot_persistent_nuisance_v2_final.py --study eps02 --figure coarse`.

The original left schematic is preserved. The right panel uses Reward-State
Quotient CPU re-probes from `experiments/persistent_nuisance_eps02/ladder_reprobes.json`,
source experiment PR #234 revision `b3db18a1`, seeds 42–56. It compares separately
fitted exact quotient `c_t[B]` (solid blue, measured-point markers) and full
three-state belief `b_t` (dashed red), **not** the reward marginal rho=b3.
Both curves use paired CPU `scalars.coarse_b` and `scalars.belief`, unlike
the separate ladder figure's archived full-belief curve. Both use the same
greedy primary rollouts, 60k/80k rows,
64-step warmup, post-final-layer-normalization embeddings and affine ridge 1e-6,
under highest JAX matmul precision.

The shared selective fresh-sample rerun rule changes only original on-policy
errors above 1. No Reward-State points qualify, so the displayed coarse
scores are unchanged. The full eight-row replacement table (including an
unplotted Trivial c[B] value), diagnosis and retrospective-selection caveat
are in `experiments/persistent_nuisance_eps02/reprobe_method.md` and
`degenerate_fit_reruns.json`. Raw scores remain alongside flagged
replacement metadata; frozen controls are not screened or changed.

Numerical checks of all new recipes show that `{1,2}` remains exactly strongly
lumpable for Trivial Quotient and Reward-State Quotient: all transition-class
and merged-emission residuals are zero. Full-State Quotient is not lumpable
(maximum transition-class residual 0.023667513945838436), so no exact `c[B]`
is claimed there. `study_audit.json` retains the action-wise audit.

The quotient merges A/B emissions. With state 3 emitting A and B with probability
0.01 each, its posterior is no longer the full-token reward marginal. The
targets differ, but rho versus c barely separates them: regressing rho
affinely on c within each seed's test rows leaves 0.187741% unexplained
variance. The final c probe error is lower in 15/15 seeds, 0.0158214382
versus rho error 0.0173380258. This pair cannot distinguish full- from
quotient-belief descriptions. Per-job
and global maximum/row-weighted mean `|c[B]-rho|` are retained in the re-probe
JSONs. The filter is applied to complete prefixes before masking, with reset
conditioning and preceding-action transition alignment. See the epsilon-02
`reprobe_method.md` for the emission matrix and independent filter test.
Across the 390 Reward-State jobs (31,200,000 test rows), the maximum target
difference is 0.16693529679300134 and the mean is 0.006613824923392835.
Across both applicable conditions, the maximum is 0.3578483565986783 and the
row-weighted mean is 0.004923498773023599.

The panel uses 26 checkpoints: indices 0–4, every fifth, and final 101, out of
102 saved checkpoints spaced by 19,922,944 environment steps through
2,012,217,344. Errors are seed-level `1-R²`; arithmetic means and pointwise
95% bands use 50,000 complete-seed bootstrap replicates, seed 20260921. The
environment-step axis is symlog including zero; the error axis is logarithmic.
The 396 × 159.5946807861328 pt size and embedded TrueType fonts are preserved.

At initialization b error is 0.1513878351 versus c error 0.3115238143;
b is better in 13/15 seeds. At the final checkpoint these are 0.1018708619
and 0.0158214382: the order reverses in every seed. The ratio of final
means is 6.4388 (about 6.5), with minimum per-seed ratio 4.4069. The mean
of per-seed ratios is a different statistic, 6.8832. The c error improves
about twentyfold, versus about 1.5-fold for b; they do not start with
similar errors.

Each error is normalized by its **own** target variance: b has three
components and c is effectively one-dimensional. This gap is not independent
of the preceding component-probe result. With b reconstructed from rho and
delta, per-row squared error is `1.5 e_rho^2 + 0.5 e_delta^2`; the delta
term accounts for 89.3858% of summed final Reward-State b SSE across seeds.
All fits use the same features, ridge and paired rows. This is descriptive
linear accessibility, not causal use or proof that the representation
contains only the quotient.

The new final-checkpoint Full-State control is explicitly a **merged-token
filter**: a three-state forward filter using not-C/C emissions, scored on
its state-3 posterior, never an exact quotient. Its error is 0.0452877839
versus b error 0.0316165476; b is better in 15/15 seeds. No Full-State
trajectory is plotted. `compare_coarse.py`, `coarse_comparison.json` and
the behavioural check are documented in the epsilon-02 `reprobe_method.md`.
Shared rendering code is retained; v2 data and method notes are excluded from this branch.

The manuscript's in-text reference to the old cycle-7 A/B total-variation
figure was removed rather than regenerated; that figure is not part of this release.
