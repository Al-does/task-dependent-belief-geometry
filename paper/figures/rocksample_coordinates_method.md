# RockSample coordinate decoding beside sampling behavior

Source revision, integrity checks, run IDs, and generation commands are in
`rocksample_learning_method.md`. Inputs are all eight update-29 reports,
at 30,408,704 environment steps. Rows identify run and seed; columns identify
the same seven rock coordinates in both panels.

Panel (a) reads `on_policy.marginals.final.per_rock[*].all.r_squared`.
Each final policy supplies 512 complete sampled-policy episodes, split into
256 fitting and 256 testing episodes. The affine probe is fitted and tuned
only on fitting episodes. Scores use all held-out decision rows, including
reset priors and post-sampling states. Each coordinate has nonzero target
variance. Negative scores remain visible and annotated; the scale is -0.2
to 1. This measures linear accessibility, not absence of information or
causal use of the decoded coordinate.

Panel (b) reads 100 times `independent_behavior.sample_given_initial_good`:
the fraction of episodes sampling a rock conditional on its quality being
Good at reset. Each policy supplies 4,096 independent complete episodes
from evaluation key seed 27183, separate from probe collection seed 9131,
fitting, testing, and checkpoint selection. The same evaluation stream is
reused across agents. Episodes are equally weighted. Initial hidden
qualities enter only this behavioral conditioning, never policy inputs
or Bayesian belief targets. Four neglected coordinates have zero samples;
run-2 seed 1 samples (1,0) in 1/2,059 initially-Good episodes (0.049%),
shown as `<0.1` rather than zero. The color scale is 0–100%.

The panels juxtapose representation scores and independent behavioral
measurements without conflating their units or episode collections. No
scripted histories or informed/relevant scoring subsets are used. The
former standalone rollout figure, including its prior-at-termination
panel, is removed from the manuscript.

Native vector PDF size: 5.5 by 3.6 inches with embedded TrueType text.
