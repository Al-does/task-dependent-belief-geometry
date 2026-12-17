# Belief-Quotient Ladder geometry: emission epsilon 0.02

Output: `belief_quotient_ladder_probe_geometry_combined_shorter.pdf`.
Generate with `python figures/combine_belief_quotient_ladder_geometry.py --study eps02`
or `python figures/plot_persistent_nuisance_v2_final.py --study eps02 --figure ladder`.

Inputs are in `experiments/persistent_nuisance_eps02/`: archived
`ladder_trajectories.json` and CPU `ladder_reprobes.json`. The
`simplex_variant_{1,2,3}_seed46.npz` files of the former simplex row are no
longer used by this figure and are not part of this release. Source experiment PR #234 revision
`b3db18a1`, transformer leaves only, seeds 42–56; no continuation study.
Full protocol, environment matrix, reward/lumpability audit, CPU validation
caveats and reproduction commands are in that directory's `reprobe_method.md`.

- **(a)** Environment schematic drawn by `schematic()` from constants in the
  plotting script, not from run data: the shared Noop transition matrix
  (off-diagonal 0.002495 and diagonal 0.995505 shown rounded to 0.0025 and
  0.9955), the emission matrix, and for each condition the sign of the
  odds-tilt exponent (effect size 2.5) of Tilt X and Tilt Y in states 1/2/3.
  "Best action" is the action with the largest next-step probability of
  state 3: X or Y where that tilt is positive, otherwise N (Noop). The values
  match manuscript Appendix C and `reprobe_method.md`. Emissions are keyed by
  study; a study without a recorded matrix renders the panel without them. The panel occupies the
  former left and right margins of the full-belief axes, which are narrowed
  from 56% to 42% of the figure width; its legend drops the word "Quotient".
- **(b)** Archived full-belief `1-R²`, all 102 shared checkpoints from 0 through
  2,012,217,344 environment steps, realized spacing 19,922,944. Frozen shuffle
  and random-input curves/inset use the 26 measured CPU checkpoints. Main
  error range remains 0.008–1.4; inset artists and bands are clipped. The
  controls zoom is moved to unused lower-left space, clear of the data curves
  and of both axes of the panel; its y ticks are 0.9 and 1.2.
- **(c)** Independently fitted rho_t=b_t(3) and delta_t=b_t(1)-b_t(2) errors use the same
  60k/80k greedy fit/test rows, warmup 64, affine ridge 1e-6, highest matmul
  precision, and post-final-layer-normalization embeddings. Points mark
  checkpoint indices 0–4, every fifth thereafter, and final 101.
All curves are means of seed-level normalized errors, with pointwise 95%
intervals from 50,000 complete-seed bootstrap replicates, seed 20260921.
Environment steps use symlog scaling including initialization, linear through
20M; error axes are logarithmic. Controls use historical whole-episode SVD
cutoff CV, 20k/20k rows and 128-step mask, not fixed ridge regularization.
Only original on-policy errors strictly above 1 are replaced, by the median
over ten independent fresh fit/test rollout samples of the same checkpoint
scored with the same unconstrained ridge probe; predictions are never clipped
or projected. Full-State seed 47 at step 19,922,944 substitutes CPU rerun
median 0.1561314955712726 for archived 57.29502128497806 (raw CPU
248.98318055785944). Raw errors remain alongside `replaced_degenerate_fit`
metadata; all other points stay unchanged. The **complete eight-row
replacement table**, exact rule and reproduction command are in
`experiments/persistent_nuisance_eps02/reprobe_method.md`, with
machine-readable details in `degenerate_fit_reruns.json`.

At the three affected checkpoints the greedy policy takes one action in more
than 99.7% of steps; the 35–109 test rows whose 32-step context holds another
previous action carry 75–99.9% of SSE. This is retrospective selection, the
flagged points are ten-sample medians while all others are single samples, and
one or two of the ten fresh samples per checkpoint again exceed 1.

The layout of deep-beliefs PR #22 is preserved above the former simplex row: the physical
size is now 396 × 319.2423941040039 pt, the kept panels remapped from the
top 71.5% of the prior 446.49285888671875 pt height so axes and fonts are
unchanged. Fonts are embedded TrueType (Matplotlib Type 42). Original v2
inputs and method notes are excluded from this branch; shared Python
adapters are retained.
