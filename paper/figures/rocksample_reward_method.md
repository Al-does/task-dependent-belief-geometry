# RockSample reward trajectories

Source revision, run IDs, input hashes, and reproduction commands are in
`rocksample_learning_method.md`. Both dense-checkpoint runs and all four
nominal seeds appear together: seed colors are shared with the probe figures;
solid circles identify run 1 and dashed squares identify run 2.

Each curve reads `on_policy.behavior.return_mean` from initialization and
updates 1, 2, 3, 4, 5, 6, 9, 14, 20, and 29. The x-axis reads actual
`env_steps` in millions: every PPO update contains 1,048,576 transitions.
Lines connect real measurements without inventing intermediate checkpoints.
All 88 compact inputs are checked against the archive manifest.

Returns average 512 complete sampled-policy evaluation episodes per agent
and checkpoint, collected separately from training. These are the same
episode collections subsequently split into 256 probe-fitting and 256
probe-test episodes. They are not training-batch rewards, nor restricted
to the probe-test half. The initial point uses the reconstructed initial
policy on its own histories. No uncertainty band is added or inferred from
between-agent variation. Separate 4,096-episode final confirmation means
remain in the endpoint table and coordinate-behavior figure.

The caption links lower reward plateaus to weak affine accessibility of a
particular posterior coordinate and near-total neglect of sampling that
rock. This is a descriptive association, not an intervention on beliefs.
Only the two r7 runs contribute; no pilot or scripted-history data enter.

Native vector PDF size: 5.5 by 2.8 inches, with embedded TrueType text.
