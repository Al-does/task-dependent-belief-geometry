# RockSample belief-steering selectivity matrices

Generator: `figures/plot_rocksample_belief_steering.py`. Its `draw()` function
also draws panel (c) of `rocksample_plateaus_steering.pdf`, which is the
figure `main.tex` includes. Run on its own, the script writes
`figures/rocksample_belief_steering.pdf`, a standalone copy of the same two
matrices that no document includes.

```bash
uv run --with matplotlib --with numpy python figures/plot_rocksample_belief_steering.py
```

Input: the six held-out confirmation reports
`agent{0,1,2}_update{29,316}.json` under
`experiments/rocksample_jax_2026_10/results/belief_steering_r7_twin_20261112/`
in a sibling `alex-rl-experiments` checkout (`--experiments-repo` overrides the
location; the reports are on its `main`). The script refuses reports whose
agent, update, header protocol (block 1, rank 4, strength 1.25), fit seed
77003, evaluation seed 88019, or 1,024-episode budget differ. All six are
loaded and checked; only update 29 is plotted.

The header says rank 4 because these files were written by the confirmation
run of the earlier four-direction protocol. The figure does not plot that
protocol. It reads the cells of variant `steer_rank128` in the same files:
the unrestricted twin displacement (no projection), after block 1, strength
1.25, which is the manuscript's twin steering. Source, checkpoint, and
protocol provenance are in `experiments/causal_interventions/README.md`.

Agents 0, 1, 2 are run 2 seed 3, run 1 seed 2, and run 2 seed 2: the three
policies on the upper return plateau. Update 29 is the manuscript's final
30,408,704-step checkpoint. Every cell has 1,024 sampled-action episodes in
which the steered rock's initial quality is fixed and the other six are
random.

Left matrix, from `picked_good_by_rock` (steered rock Good, steered towards
Bad); right matrix, from `picked_bad_by_rock` (steered rock Bad, steered
towards Good). For each steered rock (row), the fraction of episodes in which
each rock (column) is sampled, among episodes where that column's rock has
the stated initial quality. Counts pool the three agents at update 29.
Diagonal cells are the steered rock itself.

No smoothing, selection of episodes, or success thresholds are applied. The
manuscript's steering tables do not come from these files. They come from the
full-rank confirmation reports in
`results/belief_steering_cf_fullrank_r7_20261213/` and the forward-model
reports in `results/belief_steering_r7_haufe_bayes_flip_20261213/` (same
seeds); the pooled twin rates of the two runs agree to three decimals.

Standalone PDF size: 5.5 by 3.0 inches with embedded TrueType text.
