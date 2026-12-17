# RockSample plateaus and belief steering combined figure

Generator: `figures/plot_rocksample_plateaus_steering.py`, which reuses the
drawing code of `plot_rocksample.py` (`draw_reward_curves`, `draw_diagnostic`)
and `plot_rocksample_belief_steering.py` (`draw`) on three stacked subfigures.
Inputs, validation checks, and run/checkpoint provenance are unchanged: see
`rocksample_reward_method.md`, `rocksample_diagnostic_method.md`, and
`rocksample_belief_steering_method.md`.

```bash
python figures/plot_rocksample_plateaus_steering.py [--preview-dir DIR]
```

`--experiments-repo` must point at a checkout that contains both
`belief_probe_r7_20261002` and `belief_steering_r7_twin_20261112` under
`experiments/rocksample_jax_2026_10/results/`; both are on `main` of
`alex-rl-experiments` (see `experiments/causal_interventions/README.md`).

Panel (a), left. Map drawn by `draw_map()` in `plot_rocksample.py` from
constants in the script, not from run data: the 5×5 grid with (x, y) cell
coordinates from the southwest corner, the rover start (0,2), the seven rock
cells, and the east exit that ends the episode with +10, as in manuscript
Appendix H. The dashed line from the start to rock (3,4) illustrates one
Check action; its choice of rock carries no result.

Panel (a), right. On-policy episode return over training for the two
dense-checkpoint runs, four matched seeds each (seed colors; run 1 solid
circles, run 2 dashed squares). Identical curves to `rocksample_reward.pdf`,
on axes narrowed from 86% to 51% of the figure width to make room for the map.

Panel (b). Representative held-out episode diagnostics for seed 3: Bayesian
target and affine decoded P(Good) for rock (1,0) in run 1 and run 2, with
check-action ticks, plus the two seed-3 return curves. Identical content to
`rocksample_diagnostic.pdf` with the internal per-axes letters removed (the
combined figure's bold (a)/(b)/(c) labels take their place).

Panel (c). Steering selectivity at update 29 (30M steps) under the
unrestricted twin displacement (variant `steer_rank128`): fraction of episodes
sampling each rock when a Good rock is steered towards Bad (left) or a Bad
rock towards Good (right); counts pool three plateau agents over 1,024-episode
cells. Identical matrices to `rocksample_belief_steering.pdf`.

Physical size: 5.5 × 6.5 inches (396 × 468 pt), the full `\columnwidth`;
`main.tex` currently includes it at `0.85\columnwidth`. Embedded TrueType
fonts (Type 42), all artists vector.

`rocksample_reward.pdf`, `rocksample_diagnostic.pdf` and
`rocksample_belief_steering.pdf` are standalone copies of the panels that the
component scripts still write. No document includes them.
