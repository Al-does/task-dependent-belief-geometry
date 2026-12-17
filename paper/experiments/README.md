# Manuscript experiment crosswalk

This table maps every empirical item in the manuscript to its record in this
folder and to its source study under `code/experiments/`. Item names are the
LaTeX labels of the manuscript source. Source paths in the records are relative
to `code/`. The commit hashes and pull-request numbers in the records identify
revisions of the private development repository that this release was
assembled from; they are kept as provenance identifiers.

| Manuscript item | Paper-side record | Source study | Commit / PR |
| --- | --- | --- | --- |
| Passive token prediction: Figure `fig:token-simplex`, Figure `fig:token-overview`, Appendix B | [`Passive Token Prediction/`](Passive%20Token%20Prediction/) | `experiments/mess3_token_guess_cycle_2/`, leaves `ppo` and `supervised_ce`, one seed-45 run each | Results `bd9578ef` (PR #165). Cross-entropy recipe PR #163, merged at `b7140a87` |
| Belief-Quotient Ladder: Figure `fig:ladder-results`, the fold-changes in Section 3.3, Appendix C | [`persistent_nuisance_eps02/reprobe_method.md`](persistent_nuisance_eps02/reprobe_method.md) | `experiments/belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11/`, `variant_{1,2,3}_transformer`, 15 2B-step seeds 42–56 | `b3db18a1` (PR #234) |
| Coarse belief: "Tracking a coarse belief" in Section 3.3, Figure `fig:coarse-filter` | [`persistent_nuisance_eps02/reprobe_method.md`](persistent_nuisance_eps02/reprobe_method.md) (`coarse_comparison.json`) | Same agents as the ladder | `b3db18a1` (PR #234) |
| Within-class decoding: the within-class sentences of Section 3.3, Appendix G, Table `tab:within-class` | [`within_class_eps02.md`](within_class_eps02.md) | `experiments/within_class_belief_probes_2026_11/` (`eps02.py`), same agents plus the seed-42 4B continuation | `c351a350` (PR #262, merged at `6e7542fe`) |
| Ladder steering: Section 3.4, Appendix D, Tables `tab:ladder-steering-final` and `tab:ladder-steering-sites` | [`causal_interventions/README.md`](causal_interventions/README.md#activation-steering-belief-quotient-ladder) | `experiments/belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11/` (`belief_steering.py`, `steering_reference.py`), same agents | `45517b13` (PR #239, merged at `68acdb6c`) |
| Reward Relevance (Joint Reward / Marginal Reward): Figure `fig:reward-relevance`, Appendix E | [`persistent_nuisance_eps02/reprobe_method.md`](persistent_nuisance_eps02/reprobe_method.md) | `experiments/reward_factors_persistent_nuisance_eps02_jax_temp15_ctx32_2026_11/`, `{reward_both,reward_factor_1}_transformer`, 15 2B-step seeds 42–56 | `b3db18a1` (PR #234) |
| Moving-reward zero-shot transfer: Section 4.2, Appendix `app:moving-reward-steering`, Tables `tab:moving-action-map`, `tab:moving-steering-agents`, `tab:moving-steering-sites` | [`causal_interventions/README.md`](causal_interventions/README.md#moving-reward-zero-shot-transfer-joint-reward) | `experiments/two_factor_coupled_moving_reward_steering_v2_jax_2026_11/` (`steering.py`), the 15 Joint Reward agents above | `3504bfb7` (PR #240, merged at `1d56870b`) |
| RockSample diagnosis: Section 5.1, Figure `fig:rocksample` panels (a) and (b), Figures `fig:rocksample-coordinates`, `fig:rocksample-learning`, `fig:rocksample-episodes`, Tables `tab:rocksample-rock` and `tab:rocksample-divergence` | [`rocksample_PPO/README.md`](rocksample_PPO/README.md) | `experiments/rocksample_jax_2026_10/ppo_bmax_r7/`, two four-seed runs; analysis archive `results/belief_probe_r7_20261002/` | PR #175 (`81f14de1`), PR #177 (`ea6f0cb2`) |
| RockSample steering: Section 5.2, Figure `fig:rocksample` panel (c), Appendix `app:rocksample-steering` (two tables and the persistence paragraph), Appendix `app:rocksample-pc-diag` (two tables) | [`causal_interventions/README.md`](causal_interventions/README.md#twin-belief-steering-rocksample) | `experiments/rocksample_jax_2026_10/`: twin steering, forward-model control, intention study and PC diagnostic on the three upper-plateau r7 agents at 30M and 330M | PR #223 with PR #260 (merged at `df448fc3`), PR #261 (`fbeb6dec`) |

The design tables (`tab:variants`) and the environment and training
parameters in Appendices B, C, E and H restate the recipes of the studies
above; they are not results.
