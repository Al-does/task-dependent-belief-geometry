# Apples-to-apples forward-model (Haufe) belief steering with sensor-derived `1 - m_i` targets

Inference-only rerun on the six frozen upper-plateau RockSample(5,7) r7 checkpoints
(agents 0–2 at 30M / update 29 and 330M / update 316), matching the counterfactual-twin
steering protocol of `belief_steering_r7_twin_20261112` (`372b3f88`, branch tip `b99da276`)
on target belief (`1 - m_i`, where `m_i` is the exact Bayesian marginal from actual sensor
readings), site/strength tuning seeds, held-out confirmation seeds, and per-variant
norm-matched probe-orthogonal random controls.

Full side-by-side tables (pooled, per-agent, encoder geometry, `372b3f88` cross-check, and
complete tuning grids) are in `tables.md`; structured summaries are in
`selection_summary.json`, `confirmation_summary.json`, and
`confirm_agent{0,1,2}_update{29,316}.json`.

## Provenance and exact setup

- **Base code:** `origin/devin/1794511051-rocksample-steering-v6` (`b99da276`), harness
  `a267508fdeb523e95b3ef3fc42119102540bbe38`, JAX `0.11.1` (CPU, Apple M4 Max).
- **Driver/report:** `belief_steering_haufe_flip.py`,
  `belief_steering_haufe_flip_report.py`; all historical `belief_steering_r7_twin_20261112/`
  files were left untouched.
- **Frozen checkpoints (all six SHA-256 hashes verified against
  `deep-beliefs/experiments/causal_interventions/README.md`):**
  - Agent 0 (`20261002T191712Z-7f1dc1ef` seed 3 / cont `20261110T235416Z-931174c0`):
    u29 `230f733d4c02a4ae80aa065f25aab15f8f2fc9d8b21c1431bcf50c7a928d08a7`,
    u316 `fa10f7c985211d3e634311ecb337dc8f765d099eb45a3059da09511a37293c8d`.
  - Agent 1 (`20261002T182024Z-ad0c3a34` seed 2 / cont `20261110T235431Z-59f64085`):
    u29 `be500783921a4b6072456d2c5ce3ea6fb83b46c7d37e9e6c99b2475f21c6caf1`,
    u316 `c785ae86b48860d7133de8eb85c6cc2a757047f6969b3208c143021b2a81c5a9`.
  - Agent 2 (`20261002T191712Z-7f1dc1ef` seed 2 / cont `20261110T235635Z-a5eedf09`):
    u29 `0caa851d001bd6af26353e0905cf17b6fba70dd3d4065869df3b98db93a4a8a0`,
    u316 `813a5218bef4a83cf5c89f2fbece3f7044cfdabe489aac293e6fd80596574108`.
- **Cross-check against `372b3f88`:** All six reproduced baseline conditions (`intact`,
  `steer_rank128`, `steer`, `steer_rank1`, `control_steer`, `legacy_clamp`) match
  `372b3f88` to within `≤ 0.00107` on every pooled sampling rate and `≤ 0.00078` on every
  final-layer probe readout across both 30M and 330M (CPU vs. GPU float32 rounding only).
- **Sensor-derived `1 - m_i` flip rules:** At every step, `m_i` is updated purely from
  observable rover positions, actions, and sensor symbols via `update_marginals_jax` (verified
  against `envs.rocksample.belief.update_marginals` to `< 1e-5`; no hidden rock quality enters
  the map; identical map for `Good→Bad` and `Bad→Good`):
  1. **`bayes_clamp`:** `Δh = λ ((1 - m_i) - D_i(h)) e_i` — directly replaces
     `legacy_clamp`'s extreme `0/1` target with the sensor-derived `1 - m_i` target.
  2. **`bayes_add`:** `Δh = λ (1 - 2 m_i) e_i` — literal linear forward-model displacement
     for belief change `Δm_i = (1 - m_i) - m_i = 1 - 2 m_i`; exact zero push at the `0.5`
     prior before the first check, no runtime dependence on the site probe `D_i(h)`.
- **Encoder variants:**
  1. `plain_prob_uncal`: literal Section 3/4 Haufe transform (`Cov(b)^{-1} Cov(b, h)`), no
     nuisance regressors and no `(E W)^{-1}` calibration.
  2. `nuisance_prob_uncal`: joint regression with the 144 trajectory nuisance regressors
     (rover cell, time step, previous action, sensor symbol, sampled-rock indicators), without
     `(E W)^{-1}` calibration.
  3. `nuisance_prob_cal`: `calibrate(nuisance_prob, D) = (E W)^{-1} E`, the exact encoder of
     `legacy_clamp`.
- **Selection split (fit seed `41101`, 512 ep; eval seed `61307`, 512 ep per rock/direction):**
  4 sites (`block1`, `block2`, `block3`, `final_norm`) × 7 strengths
  (`λ ∈ {0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0}`) × 3 encoders × 2 rules = 168 variants plus
  `intact`. Pre-specified rule: maximize
  `(Bad→Good - Good→Bad) - max(0, intact_other_good - steered_other_good)` (ties broken by
  smaller `λ`, then earlier site). Adding an Other-Bad penalty leaves all 12 stage-specific
  selections unchanged (and changes only 1 pooled-6 selection, `bayes_clamp:plain_prob_uncal`
  from `λ=3` to `λ=2` at `block2`).
- **Held-out confirmation (fit seed `77003`, 512 ep; eval seed `88019`, 1,024 ep per
  rock/direction/condition; 21,504 episodes pooled per direction):** Every `(rule, encoder)`
  evaluated at its selected `(site*, λ*)`, `(block1, λ_b1*)`, `(block1, λ=1.0)`, and
  (when distinct) pooled-6 best, each paired with its own per-step norm-matched
  probe-orthogonal random control.

## Side-by-side held-out confirmation summary

Three agents and seven target rocks pooled (21,504 episodes per direction; Wilson 95%
half-widths ≤ 0.007). `RO` = final-layer (`final_norm`) decoded target belief;
`Shift` = mean per-step displacement norm at the intervention site.

### 30M checkpoints (update 29)

| Condition | Site, λ | Target G→B | Target B→G | Other Good | Other Bad | Final RO (G→B / B→G) | Shift norm (G→B / B→G) | Checks | Exited | Return (G→B / B→G) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `intact` | — | 0.980 | 0.013 | 0.978 | 0.013 | 0.71 / 0.14 | 0.0 / 0.0 | 2.78 | 0.998 | 48.6 / 38.8 |
| `steer_rank128` (full twin) | block1, 1.25 | **0.016** | **0.925** | **0.973** | **0.014** | 0.12 / 0.69 | 17.2 / 20.8 | 3.17 | 0.992 | 38.9 / 29.3 |
| `steer` (rank-4 twin) | block1, 1.25 | **0.015** | **0.917** | **0.976** | **0.014** | 0.12 / 0.69 | 15.6 / 19.9 | 3.28 | 0.989 | 38.9 / 29.3 |
| `steer_rank1` (rank-1 twin) | block1, 1.25 | 0.116 | 0.436 | 0.957 | 0.017 | 0.14 / 0.68 | 13.2 / 19.1 | 5.15 | 0.858 | 39.8 / 29.5 |
| `legacy_clamp` (0/1 target) | block1, 1.0 | 0.122 | 0.624 | 0.890 | 0.028 | 0.04 / 1.04 | 14.4 / 31.4 | 5.77 | 0.783 | 38.3 / 14.1 |
| **`bayes_clamp` `nuisance_prob_cal` [best]** | **block1, 1.5** | **0.041** | **0.673** | **0.899** | **0.031** | **0.05 / 1.09** | **17.4 / 41.2** | **5.03** | **0.814** | **37.7 / 5.3** |
| `bayes_clamp` `nuisance_prob_cal` [b1 λ=1] | block1, 1.0 | 0.161 | 0.636 | 0.929 | 0.025 | 0.14 / 0.91 | 12.1 / 28.9 | 5.89 | 0.804 | 39.7 / 19.0 |
| `bayes_clamp` `nuisance_prob_uncal` [best] | block1, 3.0 | 0.086 | 0.671 | 0.905 | 0.028 | 0.06 / 1.01 | 18.3 / 39.4 | 4.93 | 0.810 | 38.1 / 9.2 |
| `bayes_clamp` `plain_prob_uncal` [best] | block2, 3.0 | 0.200 | 0.209 | 0.752 | 0.029 | -0.11 / 1.14 | 49.4 / 91.4 | 9.11 | 0.667 | 34.8 / 14.4 |
| `bayes_add` `nuisance_prob_cal` [best, b1 λ=1] | block1, 1.0 | 0.053 | 0.594 | 0.784 | 0.025 | -0.06 / 0.92 | 31.0 / 30.9 | 5.99 | 0.619 | 27.1 / 13.7 |
| `bayes_add` `nuisance_prob_uncal` [best] | block1, 3.0 | 0.029 | 0.619 | 0.701 | 0.029 | -0.15 / 1.03 | 45.0 / 43.7 | 5.22 | 0.533 | 21.5 / -3.3 |
| `bayes_add` `plain_prob_uncal` [best] | block2, 2.0 | 0.237 | 0.211 | 0.713 | 0.023 | -0.18 / 1.02 | 60.5 / 63.7 | 9.30 | 0.548 | 28.4 / 19.6 |

### 330M checkpoints (update 316)

| Condition | Site, λ | Target G→B | Target B→G | Other Good | Other Bad | Final RO (G→B / B→G) | Shift norm (G→B / B→G) | Checks | Exited | Return (G→B / B→G) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `intact` | — | 0.985 | 0.010 | 0.986 | 0.011 | 0.69 / 0.14 | 0.0 / 0.0 | 2.38 | 1.000 | 49.1 / 39.2 |
| `steer_rank128` (full twin) | block1, 1.25 | **0.012** | **0.953** | **0.976** | **0.011** | 0.13 / 0.68 | 79.0 / 87.7 | 2.49 | 0.999 | 39.0 / 29.4 |
| `steer` (rank-4 twin) | block1, 1.25 | **0.011** | **0.954** | **0.978** | **0.011** | 0.13 / 0.68 | 73.4 / 83.3 | 2.53 | 0.999 | 39.1 / 29.4 |
| `steer_rank1` (rank-1 twin) | block1, 1.25 | 0.011 | 0.846 | 0.980 | 0.010 | 0.13 / 0.65 | 62.8 / 76.7 | 2.86 | 0.992 | 39.2 / 30.4 |
| `legacy_clamp` (0/1 target) | block1, 1.0 | 0.240 | 0.676 | 0.924 | 0.014 | 0.19 / 0.66 | 77.6 / 160.0 | 4.20 | 0.925 | 39.1 / 28.8 |
| **`bayes_clamp` `nuisance_prob_cal` [best]** | **block1, 1.5** | **0.079** | **0.852** | **0.964** | **0.015** | **0.15 / 0.74** | **85.8 / 181.3** | **3.66** | **0.943** | **39.0 / 27.0** |
| `bayes_clamp` `nuisance_prob_cal` [b1 λ=1] | block1, 1.0 | 0.230 | 0.702 | 0.972 | 0.015 | 0.23 / 0.58 | 59.0 / 124.6 | 4.03 | 0.937 | 40.8 / 29.7 |
| `bayes_clamp` `nuisance_prob_uncal` [best] | block1, 3.0 | 0.135 | 0.754 | 0.942 | 0.014 | 0.18 / 0.69 | 93.3 / 211.6 | 4.41 | 0.910 | 39.2 / 26.7 |
| `bayes_clamp` `plain_prob_uncal` [best] | block2, 2.0 | 0.224 | 0.383 | 0.802 | 0.024 | 0.13 / 0.86 | 214.3 / 399.8 | 10.71 | 0.712 | 37.1 / 18.3 |
| `bayes_add` `nuisance_prob_cal` [best] | block2, 1.25 | 0.063 | 0.812 | 0.833 | 0.012 | 0.08 / 0.73 | 266.7 / 221.2 | 5.50 | 0.792 | 29.4 / 27.6 |
| `bayes_add` `nuisance_prob_cal` [b1 best] | block1, 1.25 | 0.076 | 0.778 | 0.823 | 0.015 | 0.11 / 0.67 | 220.1 / 174.6 | 4.34 | 0.741 | 26.4 / 27.0 |
| `bayes_add` `nuisance_prob_cal` [b1 λ=1] | block1, 1.0 | 0.150 | 0.699 | 0.861 | 0.013 | 0.16 / 0.57 | 174.9 / 138.0 | 4.51 | 0.785 | 30.3 / 29.5 |
| `bayes_add` `nuisance_prob_uncal` [best] | block2, 2.0 | 0.133 | 0.738 | 0.792 | 0.019 | 0.08 / 0.75 | 303.6 / 273.7 | 5.30 | 0.734 | 27.2 / 23.8 |
| `bayes_add` `plain_prob_uncal` [best] | block2, 2.0 | 0.201 | 0.370 | 0.657 | 0.027 | 0.05 / 0.86 | 413.8 / 414.3 | 11.36 | 0.498 | 23.7 / 17.0 |

---

## Core findings

### 1. Does matching the `1 - m_i` target and tuning `(site, λ)` close any of the gap with twin steering?

**Yes — it closes a meaningful share of the `legacy_clamp` gap (especially at 330M), while
leaving a substantial, unmistakable behavioral, selectivity, navigation, and efficiency gap
relative to rank-4 and full-rank twin steering at both 30M and 330M.**

- **What closes relative to `legacy_clamp` (`0/1`, `block1, λ=1.0`):**
  - **At 30M:** Tuning `bayes_clamp` (`nuisance_prob_cal`, `block1, λ=1.5`) cuts Good→Bad
    sampling 3× (`0.122 → 0.041`, nearly matching twin's `0.015`), lifts Bad→Good modestly
    (`0.624 → 0.673`), improves Other Good slightly (`0.890 → 0.899`), reduces Checks
    (`5.77 → 5.03`), and raises Exited (`0.783 → 0.814`). At fixed `λ=1.0`, simply switching
    from `0/1` to `1 - m_i` lowers shift norm (`14.4/31.4 → 12.1/28.9`), raises Other Good by
    +3.9 pp (`0.890 → 0.929`), and raises Return (`38.3/14.1 → 39.7/19.0`).
  - **At 330M (largest change vs. `legacy_clamp`):** Tuned `bayes_clamp`
    (`nuisance_prob_cal`, `block1, λ=1.5`) cuts Good→Bad **3×** (`0.240 → 0.079`), lifts
    Bad→Good by **+17.6 pp** (`0.676 → 0.852`, matching rank-1 twin's `0.846`; agent 0 reaches
    `0.021 / 0.940`), cuts Other Good collateral loss more than in half (`0.924 → 0.964`,
    only 2.2 pp below intact `0.986`), lowers Checks (`4.20 → 3.66`), and lifts Exited
    (`0.925 → 0.943`). At fixed `λ=1.0`, switching `0/1 → 1 - m_i` alone lifts Other Good from
    `0.924 → 0.972` (+4.8 pp) and B→G from `0.676 → 0.702` while cutting shift norms by ~22%.
- **What persists relative to twin steering (`steer` rank-4 and `steer_rank128` full-rank):**
  - **At 30M (large gap):** Best tuned Haufe (`bayes_clamp:nuisance_prob_cal`, `block1, λ=1.5`)
    still trails rank-4 / full-rank twin steering by **-24.4 to -25.2 pp on Bad→Good**
    (`0.673` vs. `0.917–0.925`), **-7.4 to -7.7 pp on Other Good** (`0.899` vs.
    `0.973–0.976`), **2.2× Other Bad** (`0.031` vs. `0.014`), **-17.5 to -17.8 pp on Exited**
    (`0.814` vs. `0.989–0.992`), **+1.8 Checks** (`5.03` vs. `3.28`), and **-24.0 Return on
    B→G** (`5.3` vs. `29.3`), while requiring a **2.0× larger Bad→Good shift norm**
    (`41.2` vs. `19.9–20.8`).
  - **At 330M (smaller, but still clear across every metric):** Best tuned Haufe
    (`bayes_clamp:nuisance_prob_cal`, `block1, λ=1.5`) still trails rank-4 / full-rank twin
    steering by **+6.8 pp on Good→Bad** (`0.079` vs. `0.011`; agent 1 `0.151`, agent 2 `0.065`),
    **-10.2 pp on Bad→Good** (`0.852` vs. `0.954`; agent 1 `0.801`, agent 2 `0.813`),
    **-1.4 pp on Other Good** (`0.964` vs. `0.978`), **+1.13 Checks** (`3.66` vs. `2.53`),
    **-5.6 pp on Exited** (`0.943` vs. `0.999`), and **2.1–2.2× larger Bad→Good shift norm**
    (`181.3` vs. `83.3–87.7`). It matches **rank-1** twin steering on Bad→Good (`0.852` vs.
    `0.846`) while still trailing rank-1 twin on Good→Bad (`0.079` vs. `0.011`), Other Good
    (`0.964` vs. `0.980`), Checks (`3.66` vs. `2.86`), Exited (`0.943` vs. `0.992`), and shift
    norm (`85.8/181.3` vs. `62.8/76.7`).
- **`bayes_clamp` vs. `bayes_add`:** Across every encoder and both stages, `bayes_clamp`
  strictly outperforms `bayes_add` on both behavioral score and collateral damage (`30M`:
  `0.041 / 0.673 / OG=0.899 / ex=0.814` vs. `0.053 / 0.594 / OG=0.784 / ex=0.619`; `330M`:
  `0.079 / 0.852 / OG=0.964 / ex=0.943` vs. `0.063 / 0.812 / OG=0.833 / ex=0.792`). Because
  `bayes_add` adds the full `λ(1 - 2 m_i) e_i` push on every post-check step without feedback
  from `D_i(h)`, it overshoots site beliefs (`-0.51` to `-0.74` on G→B) and applies 1.8–3.1×
  larger Good→Bad displacement norms than `bayes_clamp`.
- **Norm-matched probe-orthogonal random controls:**
  - Every confirmed Haufe variant's norm-matched random control leaves Bad→Good near zero
    (`0.008–0.057`), confirming genuine belief-directed causal signal in Haufe.
  - Under `bayes_add` (where shift norm depends only on `m_i` and is strictly matched between
    steered and control), Haufe causes **strictly more collateral damage than a random
    probe-orthogonal vector of the exact same norm** at 30M (`nuisance_prob_cal`, `block1,
    λ=1.0`, norm `31.0/30.9` vs. control `27.4/31.4`: Other Good `0.784` vs. `0.922`, Exited
    `0.619` vs. `0.816`), and similarly for `bayes_clamp` at `block1, λ=1.0` (`norm 12.1/28.9`
    vs. control `17.6/28.5`: Other Good `0.929` vs. `0.951`, Exited `0.804` vs. `0.884`). At
    330M `bayes_clamp λ=1.5`, Haufe's control shows lower Other Good (`0.852` vs. `0.964`) and
    Exited (`0.774` vs. `0.943`) largely because the control's mean shift norm grows ~40%
    larger (`125.3/249.0` vs. `85.8/181.3`) when random perturbations leave `D_i(h)` unmoved.

### 2. Does the final-layer probe-vs.-behavior dissociation still hold at matched target and comparable shift norm?

**Yes — clearly at both 30M and 330M, under both `bayes_clamp` and `bayes_add`.**

- **30M:**
  - At comparable shift norm (`bayes_clamp:nuisance_prob_cal`, `block1, λ=1.0`, norm
    `12.1 / 28.9` vs. full-rank twin `17.2 / 20.8`), Haufe pushes final-layer Bad→Good readout
    **+0.22 higher** than twin (**`0.91` vs. `0.69`**), yet achieves **28.9 pp less** Bad→Good
    sampling (**`0.636` vs. `0.925`**).
  - At tuned `(block1, λ=1.5)`, `bayes_clamp:nuisance_prob_cal` pushes final-layer readout past
    twin on **both** directions (**`0.05 / 1.09`** vs. **`0.12 / 0.69`**), yet B→G sampling
    reaches only **`0.673`** (-25.2 pp vs. twin) and G→B is `0.041`.
  - Under `bayes_add`, `nuisance_prob_cal` (`block1, λ=1.0`) drives final readout to
    **`-0.06 / 0.92`** with only `0.594` B→G sampling; `plain_prob_uncal` (`block2, λ=2.0`)
    drives final readout to **`-0.18 / 1.02`** (and `bayes_clamp` `block2, λ=3.0` to
    **`-0.11 / 1.14`**) while B→G sampling stays at **`0.209–0.211`** (>71 pp below twin).
- **330M:**
  - Tuned `bayes_clamp:nuisance_prob_cal` (`block1, λ=1.5`) drives final-layer B→G readout
    strictly *above* twin (**`0.74` vs. `0.68`**) yet achieves **10.1 pp less** B→G sampling
    (**`0.852` vs. `0.953`**) and `0.079` vs. `0.012` G→B.
  - Tuned `bayes_clamp:nuisance_prob_uncal` (`block1, λ=3.0`) matches twin's B→G readout
    (**`0.69` vs. `0.68`**) with **19.9 pp less** B→G sampling (**`0.754` vs. `0.953`**).
  - Tuned `bayes_add:nuisance_prob_cal` (`block2, λ=1.25`) pushes final readout beyond twin on
    both directions (**`0.08 / 0.73`** vs. `0.13 / 0.68`) with `0.063 G→B / 0.812 B→G`.
  - Tuned `plain_prob_uncal` drives final readout to **`0.13 / 0.86`** (`bayes_clamp`) and
    **`0.05 / 0.86`** (`bayes_add`) — strictly stronger than twin's `0.13 / 0.68` — yet B→G
    sampling is only **`0.383`** and **`0.370`** (-57 to -58 pp vs. twin).
  - *Nuance at 330M `block1, λ=1.0`:* At untuned `λ=1.0`, `bayes_clamp:nuisance_prob_cal`
    (`norm 59.0 / 124.6`) reaches a lower final readout (`0.23 / 0.58`) alongside lower B→G
    (`0.702`); once `λ` is tuned to `1.5` so readout matches/exceeds twin, the dissociation
    persists across every encoder.
  - Direct `final_norm` interventions in the tuning grid remain the starkest dissociation:
    `bayes_clamp:nuisance_prob_uncal` at `final_norm, λ=2.0` pushes final readout to
    **`-0.35 / 1.50`** (30M) and **`-0.38 / 1.52`** (330M) with only `0.336` and `0.449` B→G
    sampling and `0.52–0.53` exit rate.

### 3. Plain Haufe vs. nuisance-controlled (uncalibrated and calibrated) Haufe, and best site

- **Plain Haufe (`plain_prob_uncal`) fails badly; nuisance regression is essential.**
  - Even with the exact sensor-derived `1 - m_i` target and full 4-site × 7-strength tuning,
    literal Section 3/4 Haufe (`plain_prob_uncal`) reaches only **`0.209–0.211` B→G** at 30M
    and **`0.370–0.383` B→G** at 330M (with G→B `0.200–0.237`, Other Good `0.657–0.802`,
    Checks `9.1–11.4`, Exited `0.498–0.712`).
  - Adding the 144 trajectory nuisance regressors (`nuisance_prob_uncal`) jumps B→G by
    **+37 to +46 pp** (`0.209 → 0.671` at 30M `bayes_clamp`, `0.383 → 0.754` at 330M
    `bayes_clamp`, `0.211 → 0.619` at 30M `bayes_add`, `0.370 → 0.738` at 330M `bayes_add`),
    cuts G→B by 2–8×, cuts Checks in half, and adds +14 to +15 pp to Other Good under
    `bayes_clamp`.
- **Calibration `(E W)^{-1}` (`nuisance_prob_cal` vs. `nuisance_prob_uncal`):**
  - At **30M**, once `λ` is tuned, `bayes_clamp` calibrated (`λ=1.5`) and uncalibrated
    (`λ=3.0`) achieve nearly identical B→G (`0.673` vs. `0.671`) and Other Good (`0.899` vs.
    `0.905`), with calibration cutting G→B in half (`0.041` vs. `0.086`). Under `bayes_add`,
    calibration raises Other Good (`0.784` vs. `0.701`) and Exited (`0.619` vs. `0.533`) at
    30% smaller shift norm.
  - At **330M**, calibration clearly improves every metric: under `bayes_clamp` (`block1`),
    `nuisance_prob_cal` (`λ=1.5`) beats `nuisance_prob_uncal` (`λ=3.0`) on G→B (`0.079` vs.
    `0.135`), B→G (**`0.852` vs. `0.754`**, +9.8 pp), Other Good (`0.964` vs. `0.942`), Checks
    (`3.66` vs. `4.41`), Exited (`0.943` vs. `0.910`), and shift norm (`85.8/181.3` vs.
    `93.3/211.6`). Under `bayes_add` (`block2`), calibration (`λ=1.25` vs. `λ=2.0`) similarly
    improves G→B (`0.063` vs. `0.133`), B→G (`0.812` vs. `0.738`), Other Good (`0.833` vs.
    `0.792`), and Exited (`0.792` vs. `0.734`) at smaller shift norm.
- **Best site for Haufe:**
  - **`block1` is the best site overall at both 30M and 330M**, matching twin steering: best
    overall tuning score at `block1` is **`+0.5461`** (30M) and **`+0.7537`** (330M), versus
    `block2` (`+0.3919` / `+0.7205`), `final_norm` (`-0.0367` / `+0.1858`), and `block3`
    (`-0.1691` / `+0.1112`).
  - Both nuisance-controlled `bayes_clamp` encoders select **`block1`** at 30M, at 330M, and
    pooled across all six checkpoints. Only literal `plain_prob_uncal` (both rules, both
    stages) and 330M `bayes_add` nuisance encoders prefer `block2` over `block1`.
  - `block3` and `final_norm` perform poorly across every rule and encoder (B→G ≤ `0.336` at
    30M and ≤ `0.449` at 330M), despite having the highest linear probe R² (`0.900–0.968`).

## Implications for `deep-beliefs` Section 5.2 and Appendix `app:rocksample-steering`

1. **The main scientific conclusion holds cleanly under a strictly apples-to-apples
   sensor-derived `1 - m_i` comparison:** Forward-model (Haufe) steering still trails
   rank-4 and full-rank counterfactual-twin steering on effectiveness, selectivity,
   navigation stability, shift-norm efficiency, and probe-vs.-behavior alignment at both
   30M and 330M.
2. **Important quantitative update vs. `legacy_clamp` at 330M:** Unlike the earlier untuned
   `0/1` `legacy_clamp` (`0.240 / 0.676 / OG=0.924` at 330M), a properly target-matched and
   tuned calibrated nuisance-controlled Haufe clamp (`bayes_clamp`, `block1, λ=1.5`) closes
   roughly half to two-thirds of `legacy_clamp`'s gap at 330M — reaching **`0.079 G→B /
   0.852 B→G / 0.964 Other Good / 0.943 Exited`** (comparable to rank-1 twin's `0.846` B→G,
   though still clearly behind rank-4 twin's `0.011 / 0.954 / 0.978 / 0.999` at >2× larger
   B→G shift norm). Manuscript text should report this stronger, fair baseline rather than
   attributing `legacy_clamp`'s `0.240 / 0.676 / 0.924` gap solely to the regression map.
3. **At 30M and for literal plain Haufe, the gap remains stark:** At 30M, even the best tuned
   calibrated nuisance Haufe (`0.041 / 0.673 / OG=0.899 / ex=0.814`, final readout `0.05/1.09`)
   leaves a 25 pp Bad→Good deficit and 7.7 pp Other Good deficit relative to rank-4 twin
   (`0.015 / 0.917 / OG=0.976 / ex=0.989`, final readout `0.12/0.69`). And literal Section 3/4
   plain Haufe (`plain_prob_uncal`) fails severely at both 30M (`0.209` B→G) and 330M
   (`0.383` B→G) even when fully tuned with the exact sensor-derived `1 - m_i` target.

## Limitations

- Three upper-plateau agents on one RockSample(5,7) layout; Wilson 95% intervals pool episodes
  and do not capture training-seed variance.
- The tuning grid capped `λ ≤ 3.0`; uncalibrated `nuisance_prob_uncal` (`bayes_clamp`) hits
  `λ = 3.0` on the upper boundary because `(E W)_ii ≈ 0.45–0.49` scales its effective step by
  ~0.5×, whereas its calibrated counterpart `nuisance_prob_cal` (whose effective step at
  `λ = 1.5` equals uncalibrated `λ ≈ 3.0`) peaks strictly inside the grid at `λ = 1.5` at
  both 30M and 330M and degrades at `λ = 2.0` and `λ = 3.0` (`score: 0.546 → 0.480 → 0.244`
  at 30M; `0.754 → 0.723 → 0.537` at 330M).
- No manuscript `.tex` files were modified in this run.
