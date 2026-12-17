# RockSample diagnostic figure

Source revision, input hashes, run IDs, and reproduction commands are in
`rocksample_learning_method.md`. All eight final reports use update 29,
30,408,704 training environment steps, from the two dense-checkpoint runs.

Panels A and B read the final `on_policy.example` for seed 3 in each run.
The adapter selects the first held-out episode under its fixed episode split;
there is no effect-size selection. Both examples have the same episode index
but different policy-generated histories. Lines show column 0 (rock at (1,0))
of `targets` and raw affine `predictions`. Targets condition on actions,
emitted sensor symbols, and observed positions, never rewards or hidden
qualities. They describe current quality at decision time. Tick marks denote
literal action 5 (Check rock 0); its update appears at the next decision.
Predictions outside [0,1] remain visible. Both episode panels share time and
probability limits, padded to retain all raw predictions.

Panel C reads `on_policy.behavior.return_mean` for seed 3 in both runs,
at initialization and all ten saved checkpoints. Solid circles identify
run 1; dashed squares identify run 2, retaining seed 3's purple color.
The x-axis uses actual training environment steps in millions, not update
indices or episode time. Means average all 512 evaluation episodes per
checkpoint. Lines only connect archived measurements. These histories differ
from the separate 4,096-episode final behavior-confirmation stream; see
`rocksample_reward_method.md` for the return-curve protocol.

The plot is an on-policy accessibility diagnostic, not a causal intervention,
proof of a unique Bayesian model, or evidence that the coordinate is entirely
absent from the network. No scripted-action fits or informed/relevant subset
scores are included. These examples supplement the aggregate coordinate
scores and independent rollouts in `rocksample_coordinates.pdf`.

All three panels appear in one horizontal row with square plotting boxes.
Only the first episode panel repeats the shared probability-axis label;
the reward panel retains its own return scale and training-step axis.
Native vector PDF size: 5.5 by 2.4 inches with embedded TrueType text.
