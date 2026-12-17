# RockSample representative episodes for every agent and rock

Source revision, integrity checks, run IDs, and generation commands are in
`rocksample_learning_method.md`. This reproduces the data and arrangement
of `report/coordinates_on_policy.png` in the r7 analysis archive as a vector
figure at native manuscript width. The title is “Representative Episode.”

Each of eight rows reads `on_policy.example` from one final update-29 report.
The adapter selects the first held-out episode under its fixed fitting/test
split, not by effect size. All seven columns in a row share that episode's
history; different policies generate different histories. Column labels use
rock coordinates instead of zero-indexed rock identifiers. Black lines read
the seven `targets`; seed-colored lines read raw affine `predictions` from
the final normalized policy embedding. These are decoded probabilities,
not individual raw activation units. Lines preserve the archived plot's
linear interpolation between consecutive decision rows.

Targets describe current quality before the next action, conditioning on
observed actions, positions, and sensor readings, never rewards or hidden
qualities. Full histories are filtered from reset and the example retains
all decision rows. Predictions are unprojected and unclipped. All panels
share a time axis and a probability axis padded beyond the minimum and
maximum prediction across the eight examples, so out-of-range values remain
visible. Final time points range from 28 to 34. Font sizes and row/column
labels are set at native size instead of shrinking the archive's large PNG.

These fixed examples illustrate localized mismatch and do not replace
aggregate held-out scoring or the independent rollout confirmation. No
new episodes, probes, training, or scripted-action histories are generated.

Native vector PDF size: 5.5 by 6.3 inches with embedded TrueType text.
