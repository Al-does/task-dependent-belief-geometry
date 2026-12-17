"""Apples-to-apples forward-model (Haufe) belief steering with a 1 - m_i flip target.

Uses the six frozen upper-plateau RockSample r7 checkpoints (agents 0-2 at
30M / update 29 and 330M / update 316) and the exact fit/eval seeds of the
counterfactual-twin protocol:
- Selection split: fit seed 41101 (512 ep), eval seed 61307 (512 ep).
- Confirmation split: fit seed 77003 (512 ep), eval seed 88019 (1,024 ep).
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.rocksample_jax_2026_10 import belief_probe as bp
from experiments.rocksample_jax_2026_10 import belief_steering as bs
from experiments.rocksample_jax_2026_10 import belief_steering_cf as cf
from experiments.rocksample_jax_2026_10 import belief_steering_continuation as continuation
from experiments.rocksample_jax_2026_10 import env as rs
from experiments.rocksample_jax_2026_10 import model as tm
from experiments.rocksample_jax_2026_10.belief_steering_cf_explore import DIRECTIONS

SITE_NAMES = ("block1", "block2", "block3", "final_norm")
LAMBDA_GRID = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
ALL_RULES = ("site_clamp", "bayes_add", "bayes_clamp")
BAYES_RULES = ("bayes_add", "bayes_clamp")

TUNE_FIT_SEED = 41101
TUNE_EVAL_SEED = 61307
CONFIRM_FIT_SEED = 77003
CONFIRM_EVAL_SEED = 88019

ENCODER_VARIANTS = {
    "plain_prob_uncal": dict(encoder="plain_prob", calibrated=False),
    "nuisance_prob_uncal": dict(encoder="nuisance_prob", calibrated=False),
    "nuisance_prob_cal": dict(encoder="nuisance_prob", calibrated=True),
}

EXPECTED_CHECKPOINT_SHA256 = {
    (0, 29): "230f733d4c02a4ae80aa065f25aab15f8f2fc9d8b21c1431bcf50c7a928d08a7",
    (1, 29): "be500783921a4b6072456d2c5ce3ea6fb83b46c7d37e9e6c99b2475f21c6caf1",
    (2, 29): "0caa851d001bd6af26353e0905cf17b6fba70dd3d4065869df3b98db93a4a8a0",
    (0, 316): "fa10f7c985211d3e634311ecb337dc8f765d099eb45a3059da09511a37293c8d",
    (1, 316): "c785ae86b48860d7133de8eb85c6cc2a757047f6969b3208c143021b2a81c5a9",
    (2, 316): "813a5218bef4a83cf5c89f2fbece3f7044cfdabe489aac293e6fd80596574108",
}


def verify_checkpoint_sha256(agent: int, update: int, sha256: str) -> None:
    expected = EXPECTED_CHECKPOINT_SHA256[(agent, update)]
    if sha256 != expected:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for agent {agent} update {update}: "
            f"got {sha256}, expected {expected}"
        )


def load_verified(agent: int, update: int):
    mapping = continuation.mappings()[agent]
    params, env, spec, provenance = continuation.load(mapping, update)
    verify_checkpoint_sha256(agent, update, provenance["sha256"])
    return mapping, params, env, spec, provenance


def fit_haufe_only(spec, env, params, episodes: int, seed: int) -> dict:
    """Fit prob decoders and plain/nuisance Haufe encoders identically to cf.fit."""
    rows = bp.collect(spec, env, params, params, episodes=episodes, key_seed=seed)
    data = bp.targets(rows, env)
    valid = rows["valid"]
    h = np.asarray(bs.replay(spec, params, rows["obs"]))[valid].astype(np.float64)
    m = data.marginals
    nuisance = bs.nuisance_features(rows, env)
    fits = [bs.affine(h[:, s], m) for s in range(cf.SITES)]
    decoder = np.stack([f[0] for f in fits])
    offset = np.stack([f[1] for f in fits])
    plain_enc = np.stack([bs.affine(m, h[:, s])[0] for s in range(cf.SITES)])
    nuis_enc = np.stack([bs.nuisance_encoder(m, nuisance, h[:, s]) for s in range(cf.SITES)])
    pred = np.einsum("nsd,sdk->nsk", h, decoder) + offset
    r2 = (1 - ((pred - m[:, None]) ** 2).sum(0) / ((m - m.mean(0)) ** 2).sum(0)).tolist()
    return dict(
        rows=int(valid.sum()),
        decoder=dict(prob=decoder),
        offset=dict(prob=offset),
        encoder=dict(plain_prob=plain_enc, nuisance_prob=nuis_enc),
        r2=dict(prob=r2),
    )


def encoder_matrix(fitted: dict, variant_name: str) -> np.ndarray:
    spec = ENCODER_VARIANTS[variant_name]
    raw = fitted["encoder"][spec["encoder"]]
    if spec["calibrated"]:
        return cf.calibrate(raw, fitted["decoder"]["prob"])
    return raw


def encoder_diagnostics(fitted: dict) -> dict:
    w = fitted["decoder"]["prob"]
    out = {}
    for vname in ENCODER_VARIANTS:
        enc = encoder_matrix(fitted, vname)
        sites = []
        for s in range(cf.SITES):
            ew = enc[s] @ w[s]
            diag = np.diag(ew)
            off = ew - np.diag(diag)
            sites.append(
                dict(
                    site=SITE_NAMES[s],
                    row_norms=np.linalg.norm(enc[s], axis=1).tolist(),
                    ew_diag=diag.tolist(),
                    ew_offdiag_max=float(np.max(np.abs(off))),
                    ew_cond=float(np.linalg.cond(ew)),
                )
            )
        out[vname] = sites
    return out


def haufe_intervention(
    fitted: dict,
    rock: int,
    *,
    variant: str | None = None,
    site: int = 0,
    strength: float = 1.0,
    flip: bool = True,
    good: bool | None = None,
    control: bool = False,
    null_seed: int = 0,
) -> dict:
    """Construct an array-only Haufe (or intact) intervention for rollout_fast.

    When ``flip=True``, ``target = 1 - D_i(h)`` so ``delta = lam * (1 - 2 * D_i(h)) * e_i``.
    The returned arrays do not depend on ``good`` when ``flip=True``.
    """
    w = fitted["decoder"]["prob"]
    d_model = w.shape[1]
    e = np.zeros((cf.SITES, d_model), dtype=np.float64)
    lam = np.zeros(cf.SITES, dtype=np.float64)
    if variant is not None:
        e = encoder_matrix(fitted, variant)[:, rock]
        lam[site] = strength
    if flip:
        target = 0.0
    else:
        if good is None:
            raise ValueError("good must be provided when flip=False")
        target = 0.0 if good else 1.0
    null = np.zeros((cf.SITES, d_model), dtype=np.float64)
    rng = np.random.default_rng(null_seed + 7919 * rock)
    for s in range(cf.SITES):
        q = np.linalg.qr(w[s])[0]
        z = rng.normal(size=d_model)
        z -= q @ (q.T @ z)
        null[s] = z / np.linalg.norm(z)
    iv = dict(
        d=w[:, :, rock],
        b=fitted["offset"]["prob"][:, rock],
        e=e,
        lam=lam,
        target=np.asarray(target),
        flip=np.asarray(bool(flip)),
        control=np.asarray(bool(control)),
        null=null,
        gate_steer=np.asarray((1.0, 1.0)),
        ro_w=w[cf.SITES - 1],
        ro_b=fitted["offset"]["prob"][cf.SITES - 1],
        lin=np.zeros((2, cf.SITES, d_model, d_model), dtype=np.float64),
        off=np.zeros((2, cf.SITES, d_model), dtype=np.float64),
    )
    return {
        k: jnp.asarray(v, dtype=bool if k in ("control", "flip") else jnp.float32)
        for k, v in iv.items()
    }


def twin_intervention(
    fitted: dict,
    rock: int,
    *,
    site: int = 0,
    rank: int = 4,
    strength: float = 1.25,
    control: bool = False,
    null_seed: int = 0,
) -> dict:
    """Twin displacement intervention in the same array schema as haufe_intervention."""
    iv = haufe_intervention(
        fitted, rock, variant=None, flip=True, control=control, null_seed=null_seed
    )
    d_model = fitted["decoder"]["prob"].shape[1]
    lin = np.zeros((2, cf.SITES, d_model, d_model), dtype=np.float64)
    off = np.zeros((2, cf.SITES, d_model), dtype=np.float64)
    u = fitted["basis_all"][site, rock, :rank]
    p = strength * (u.T @ u)
    m = fitted["reflect"][0, site, rock] @ p
    lin[:, site] = m[:, :-1]
    off[:, site] = m[:, -1]
    iv["lin"] = jnp.asarray(lin, dtype=jnp.float32)
    iv["off"] = jnp.asarray(off, dtype=jnp.float32)
    return iv


def update_marginals_jax(
    m: jax.Array,
    rover: jax.Array,
    action: jax.Array,
    symbol: jax.Array,
    env: rs.RockSampleParams,
) -> jax.Array:
    """Exact JAX equivalent of envs.rocksample.belief.update_marginals."""
    rocks = jnp.asarray(env.rocks, dtype=jnp.int32)
    is_check = action >= rs.NUM_BASE_ACTIONS
    chk_rock = jnp.clip(action - rs.NUM_BASE_ACTIONS, 0, env.k - 1)
    offset = (rover - rocks[chk_rock]).astype(jnp.float32)
    distance = jnp.sqrt(jnp.sum(offset**2))
    efficiency = jnp.power(2.0, -distance / env.half_efficiency_distance)
    sign = jnp.where(symbol == rs.Observation.GOOD, 1.0, -1.0)
    good_likelihood = 0.5 * (1.0 + efficiency * sign)
    m_r = m[chk_rock]
    good_mass = m_r * good_likelihood
    evidence = good_mass + (1.0 - m_r) * (1.0 - good_likelihood)
    m_new = good_mass / jnp.maximum(evidence, 1e-12)
    valid_sym = (symbol == rs.Observation.GOOD) | (symbol == rs.Observation.BAD)
    m_checked = m.at[chk_rock].set(jnp.where(valid_sym, m_new, m_r))
    m_out = jnp.where(is_check, m_checked, m)
    at_rock = jnp.all(rocks == rover[None, :], axis=-1)
    return jnp.where((action == rs.Action.SAMPLE) & at_rock, 0.0, m_out)


@partial(jax.jit, static_argnames=("spec", "env", "episodes", "use_lin", "rule"))
def rollout_fast(
    spec,
    env,
    params,
    iv,
    *,
    episodes: int,
    seed: int,
    rock: int,
    good: bool,
    use_lin: bool = False,
    rule: str = "site_clamp",
):
    """Exact closed-loop rollout matching cf.rollout without unused twin replay.

    ``rule`` selects the Haufe displacement formula when ``use_lin=False``:
    - ``"site_clamp"``: ``lam * (target - D_i(h)) * e_i`` with ``target = 1 - D_i(h)`` if ``iv["flip"]`` else ``iv["target"]``.
    - ``"bayes_add"``: ``lam * (1 - 2 * m_i) * e_i`` using the sensor-derived Bayes marginal ``m_i``.
    - ``"bayes_clamp"``: ``lam * ((1 - m_i) - D_i(h)) * e_i`` using the sensor-derived Bayes marginal ``m_i``.
    """
    if rule not in ALL_RULES:
        raise ValueError(f"Unknown rule: {rule}")
    track_bayes = (not use_lin) and (rule in BAYES_RULES)
    obs, state = jax.vmap(partial(rs.reset, env))(
        jax.random.split(jax.random.key(seed), episodes)
    )
    state = state._replace(qualities=state.qualities.at[:, rock].set(jnp.asarray(good, bool)))
    initial_good = state.qualities
    cache = jax.vmap(lambda _: tm.empty_cache(spec))(jnp.arange(episodes))
    m_init = jnp.full((episodes, env.k), 0.5, dtype=jnp.float32)
    column = cf.check_index(env, rock)
    rocks = jnp.asarray(env.rocks)

    def encode(c, o, active, m_rock):
        is_check = o[column] > 0.5
        gs = jnp.where(is_check, iv["gate_steer"][0], iv["gate_steer"][1]) * active
        stats = []
        readout = []
        kind = jnp.where(is_check, 0, 1)

        def transform(i, x):
            h = x.reshape(-1)
            before = h @ iv["d"][i] + iv["b"][i]
            if use_lin:
                delta = gs * (h @ iv["lin"][kind, i] + iv["off"][kind, i])
            elif rule == "bayes_add":
                delta = gs * (iv["lam"][i] * (1.0 - 2.0 * m_rock) * iv["e"][i])
            elif rule == "bayes_clamp":
                delta = gs * (iv["lam"][i] * ((1.0 - m_rock) - before) * iv["e"][i])
            else:
                target = jnp.where(iv["flip"], 1.0 - before, iv["target"])
                delta = gs * (iv["lam"][i] * (target - before) * iv["e"][i])
            delta = jnp.where(iv["control"], jnp.linalg.norm(delta) * iv["null"][i], delta)
            after = (h + delta) @ iv["d"][i] + iv["b"][i]
            stats.append(jnp.stack((before, after, jnp.linalg.norm(delta))))
            readout.append((h + delta) @ iv["ro_w"] + iv["ro_b"])
            return (h + delta).reshape(x.shape)

        z, c = tm.encode_step(spec, params, c, o, residual_transform=transform)
        return z, c, jnp.stack(stats), readout[-1]

    def advance(carry, _):
        obs, state, cache, m, done, sampled, key = carry
        active = ~sampled[:, rock]
        z, cache, stats, readout = jax.vmap(encode)(cache, obs, active, m[:, rock])
        key, ak, ek = jax.random.split(key, 3)
        logits, _ = tm.heads(params, z)
        action = jax.random.categorical(ak, logits).astype(jnp.int32)
        out = jax.vmap(partial(rs.step, env))(jax.random.split(ek, episodes), state, action)
        m_next = (
            jax.vmap(lambda mi, r, a, s: update_marginals_jax(mi, r, a, s, env))(
                m, state.rover, action, out.state.symbol
            )
            if track_bayes
            else m
        )
        valid = ~done
        picked = (
            (action == 4)[:, None]
            & jnp.all(state.rover[:, None] == rocks, axis=-1)
            & valid[:, None]
        )
        live = valid & active
        unsampled = valid[:, None] & ~sampled
        row = (
            readout * unsampled,
            unsampled,
            picked,
            (action == 5 + rock) & live,
            out.reward * valid,
            stats * live[:, None, None],
            live,
            jnp.all(state.rover == rocks[rock], axis=-1) & live,
            out.terminated & valid,
            valid,
        )
        return (
            out.obs,
            out.state,
            cache,
            m_next,
            done | out.terminated | out.truncated,
            sampled | picked,
            key,
        ), row

    carry = (
        obs,
        state,
        cache,
        m_init,
        jnp.zeros(episodes, bool),
        jnp.zeros((episodes, env.k), bool),
        jax.random.key(seed + 1),
    )
    _, rows = jax.lax.scan(advance, carry, jnp.arange(env.episode_length))
    readout, unsampled, picked, checks, rewards, stats, live, visits, exits, valid = rows
    return dict(
        readout=readout.sum(0),
        readout_steps=unsampled.sum(0),
        readout_time=readout[:, :, rock].sum(1),
        readout_time_steps=unsampled[:, :, rock].sum(1),
        picked=picked.any(0),
        checks=checks.sum(0),
        returns=rewards.sum(0),
        stats=stats.sum((0, 1)),
        live=live.sum(),
        initial_good=initial_good,
        visits=visits.any(0),
        exits=exits.any(0),
        length=valid.sum(0),
    )


def tune_variant_name(enc: str, site: int, lam: float, rule: str = "site_clamp") -> str:
    prefix = "flip" if rule == "site_clamp" else rule
    return f"{prefix}_{enc}_{SITE_NAMES[site]}_lam{lam:g}"


def variant_key(enc: str, rule: str, rules: tuple[str, ...] = ("site_clamp",)) -> str:
    return enc if rules == ("site_clamp",) else f"{rule}:{enc}"


def tune_variants(rules: tuple[str, ...] = ("site_clamp",)) -> dict[str, dict]:
    out = dict(intact=dict(kind="intact", site=0))
    for rule in rules:
        for enc in ENCODER_VARIANTS:
            for site in range(cf.SITES):
                for lam in LAMBDA_GRID:
                    out[tune_variant_name(enc, site, lam, rule=rule)] = dict(
                        kind="haufe_flip",
                        rule=rule,
                        variant=enc,
                        site=site,
                        strength=lam,
                        flip=True,
                        control=False,
                    )
    return out


def pool_tune_metrics(reports: list[dict], name: str, site: int) -> dict:
    gb_cells = [r["cells"][f"{rock}|Good→Bad|{name}"] for r in reports for rock in range(7)]
    bg_cells = [r["cells"][f"{rock}|Bad→Good|{name}"] for r in reports for rock in range(7)]
    both = gb_cells + bg_cells
    gb = sum(round(c["target"] * c["episodes"]) for c in gb_cells) / sum(c["episodes"] for c in gb_cells)
    bg = sum(round(c["target"] * c["episodes"]) for c in bg_cells) / sum(c["episodes"] for c in bg_cells)
    og = sum(c["other_good_counts"][0] for c in both) / sum(c["other_good_counts"][1] for c in both)
    ob = sum(c["other_bad_counts"][0] for c in both) / sum(c["other_bad_counts"][1] for c in both)
    return dict(
        gb=float(gb),
        bg=float(bg),
        other_good=float(og),
        other_bad=float(ob),
        readout_gb=float(np.mean([c["readout_target"] for c in gb_cells])),
        readout_bg=float(np.mean([c["readout_target"] for c in bg_cells])),
        shift_norm_gb=float(np.mean([c["shift_norm"][site] for c in gb_cells])),
        shift_norm_bg=float(np.mean([c["shift_norm"][site] for c in bg_cells])),
        checks=float(np.mean([c["checks"] for c in both])),
        exit=float(np.mean([c["exit"] for c in both])),
        return_gb=float(np.mean([c["mean_return"] for c in gb_cells])),
        return_bg=float(np.mean([c["mean_return"] for c in bg_cells])),
    )


def selection_score(metrics: dict, intact_other_good: float) -> float:
    """Pre-specified selection objective: (B->G - G->B) - max(0, intact_OG - steered_OG)."""
    return float((metrics["bg"] - metrics["gb"]) - max(0.0, intact_other_good - metrics["other_good"]))


def select_from_tuning(reports: list[dict], rules: tuple[str, ...] = ("site_clamp",)) -> dict:
    """Select best (site, lambda) overall and best lambda at block1 per (rule, encoder)."""
    intact = pool_tune_metrics(reports, "intact", 0)
    intact_og = intact["other_good"]
    intact_ob = intact["other_bad"]
    out = dict(
        rule="(Bad->Good - Good->Bad) - max(0, intact_other_good - steered_other_good); "
        "ties broken by smaller lambda, then earlier site",
        rules=list(rules),
        intact=intact,
        variants={},
    )
    for flip_rule in rules:
        for enc in ENCODER_VARIANTS:
            grid_rows = []
            for site in range(cf.SITES):
                for lam in LAMBDA_GRID:
                    name = tune_variant_name(enc, site, lam, rule=flip_rule)
                    m = pool_tune_metrics(reports, name, site)
                    sc = selection_score(m, intact_og)
                    sc_ob = float(sc - max(0.0, m["other_bad"] - intact_ob))
                    grid_rows.append(
                        dict(
                            name=name,
                            rule=flip_rule,
                            encoder=enc,
                            site=site,
                            site_name=SITE_NAMES[site],
                            strength=lam,
                            score=sc,
                            score_with_ob_penalty=sc_ob,
                            **m,
                        )
                    )

            def rank_key(row):
                return (-round(row["score"], 9), row["strength"], row["site"])

            best_overall = min(grid_rows, key=rank_key)
            best_block1 = min((r for r in grid_rows if r["site"] == 0), key=rank_key)
            out["variants"][variant_key(enc, flip_rule, rules)] = dict(
                rule=flip_rule,
                encoder=enc,
                best_overall=best_overall,
                best_block1=best_block1,
                grid=grid_rows,
            )
    return out


def build_confirm_variants(selection: dict, update: int) -> dict[str, dict]:
    """Build confirmation conditions for a checkpoint stage (29=30M or 316=330M)."""
    stage_key = "30M" if update == 29 else "330M"
    rules = tuple(selection.get("rules", ("site_clamp",)))
    stage_sel = selection[stage_key]["variants"]
    pooled_sel = selection["pooled_all6"]["variants"]

    out = {
        "intact": dict(kind="intact", site=0, roles=["baseline"]),
        "steer_rank128": dict(kind="twin", site=0, rank=128, strength=1.25, control=False, roles=["baseline"]),
        "steer": dict(kind="twin", site=0, rank=4, strength=1.25, control=False, roles=["baseline"]),
        "steer_rank1": dict(kind="twin", site=0, rank=1, strength=1.25, control=False, roles=["baseline"]),
        "control_steer": dict(kind="twin", site=0, rank=4, strength=1.25, control=True, roles=["baseline"]),
        "legacy_clamp": dict(
            kind="haufe_legacy",
            rule="site_clamp",
            variant="nuisance_prob_cal",
            site=0,
            strength=1.0,
            flip=False,
            control=False,
            roles=["baseline"],
        ),
        "control_legacy_clamp": dict(
            kind="haufe_legacy",
            rule="site_clamp",
            variant="nuisance_prob_cal",
            site=0,
            strength=1.0,
            flip=False,
            control=True,
            roles=["baseline"],
        ),
    }

    for flip_rule in rules:
        for enc in ENCODER_VARIANTS:
            vkey = variant_key(enc, flip_rule, rules)
            role_map: dict[tuple[int, float], list[str]] = {}
            b_ov = stage_sel[vkey]["best_overall"]
            b_b1 = stage_sel[vkey]["best_block1"]
            b_p6 = pooled_sel[vkey]["best_overall"]
            for role, (site, lam) in (
                ("best", (int(b_ov["site"]), float(b_ov["strength"]))),
                ("block1_best", (0, float(b_b1["strength"]))),
                ("block1_lam1", (0, 1.0)),
                ("pooled6_best", (int(b_p6["site"]), float(b_p6["strength"]))),
            ):
                role_map.setdefault((site, lam), []).append(role)
            for (site, lam), roles in role_map.items():
                name = tune_variant_name(enc, site, lam, rule=flip_rule)
                out[name] = dict(
                    kind="haufe_flip",
                    rule=flip_rule,
                    variant=enc,
                    site=site,
                    strength=lam,
                    flip=True,
                    control=False,
                    roles=roles,
                )
                out[f"control_{name}"] = dict(
                    kind="haufe_flip",
                    rule=flip_rule,
                    variant=enc,
                    site=site,
                    strength=lam,
                    flip=True,
                    control=True,
                    roles=[f"control_{r}" for r in roles],
                )
    return out


def eval_variant(spec, env, params, fitted: dict, rock: int, good: bool, meta: dict, episodes: int, seed: int) -> dict:
    kind = meta["kind"]
    if kind == "intact":
        iv = haufe_intervention(fitted, rock, variant=None, flip=True)
        values = rollout_fast(spec, env, params, iv, episodes=episodes, seed=seed, rock=rock, good=good, use_lin=False)
    elif kind == "twin":
        iv = twin_intervention(
            fitted,
            rock,
            site=meta["site"],
            rank=meta["rank"],
            strength=meta["strength"],
            control=meta["control"],
        )
        values = rollout_fast(spec, env, params, iv, episodes=episodes, seed=seed, rock=rock, good=good, use_lin=True)
    elif kind in ("haufe_flip", "haufe_legacy"):
        rule = meta.get("rule", "site_clamp")
        iv = haufe_intervention(
            fitted,
            rock,
            variant=meta["variant"],
            site=meta["site"],
            strength=meta["strength"],
            flip=meta["flip"],
            good=good if not meta["flip"] else None,
            control=meta["control"],
        )
        values = rollout_fast(
            spec,
            env,
            params,
            iv,
            episodes=episodes,
            seed=seed,
            rock=rock,
            good=good,
            use_lin=False,
            rule=rule,
        )
    else:
        raise ValueError(f"Unknown variant kind: {kind}")
    return cf.summarize(values, rock)


def parse_rules(raw: str) -> tuple[str, ...]:
    rules = tuple(r.strip() for r in raw.split(",") if r.strip())
    for r in rules:
        if r not in ALL_RULES:
            raise ValueError(f"Unknown rule {r!r}; expected subset of {ALL_RULES}")
    if not rules:
        raise ValueError("At least one rule must be specified")
    return rules


def run_tune(args) -> None:
    rules = parse_rules(args.rules)
    mapping, params, env, spec, provenance = load_verified(args.agent, args.update)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"tune_agent{args.agent}_update{args.update}.json"
    state = (
        json.loads(path.read_text())
        if path.exists()
        else dict(
            mode="tune",
            rules=list(rules),
            agent=args.agent,
            update=args.update,
            run=mapping["source_run"],
            continuation_run=mapping["continuation_run"],
            seed_index=mapping["seed"],
            checkpoint_sha256=provenance["sha256"],
            checkpoint_steps=provenance["lifetime_steps"],
            fit_seed=TUNE_FIT_SEED,
            fit_episodes=args.fit_episodes,
            eval_seed=TUNE_EVAL_SEED,
            episodes=args.episodes,
            lambda_grid=list(LAMBDA_GRID),
            sites=list(SITE_NAMES),
            encoder_variants=list(ENCODER_VARIANTS),
            revision=bp.revision(bp.ROOT),
            harness_revision=bp.revision(bp.ROOT.parents[2] / "rl-harness"),
            cells={},
        )
    )
    fitted = fit_haufe_only(spec, env, params, args.fit_episodes, TUNE_FIT_SEED)
    state["fit"] = dict(
        rows=fitted["rows"],
        r2=fitted["r2"],
        encoder_diagnostics=encoder_diagnostics(fitted),
    )
    variants = tune_variants(rules)
    start = time.time()
    for rock in range(env.k):
        for good, direction in DIRECTIONS:
            for name, meta in variants.items():
                key = f"{rock}|{direction}|{name}"
                if key in state["cells"]:
                    continue
                state["cells"][key] = eval_variant(
                    spec, env, params, fitted, rock, bool(good), meta, args.episodes, TUNE_EVAL_SEED
                )
            path.write_text(json.dumps(state, allow_nan=False) + "\n")
            print(
                f"[tune a{args.agent} u{args.update}] rock {rock} {direction} done {time.time() - start:.0f}s",
                flush=True,
            )
    print(f"complete {path}", flush=True)


def run_select(args) -> None:
    rules = parse_rules(args.rules)
    tune_dir = args.tune_dir or args.output
    args.output.mkdir(parents=True, exist_ok=True)
    r30 = [json.loads((tune_dir / f"tune_agent{a}_update29.json").read_text()) for a in range(3)]
    r330 = [json.loads((tune_dir / f"tune_agent{a}_update316.json").read_text()) for a in range(3)]
    summary = {
        "rules": list(rules),
        "fit_seed": TUNE_FIT_SEED,
        "eval_seed": TUNE_EVAL_SEED,
        "fit_episodes": r30[0]["fit_episodes"],
        "eval_episodes": r30[0]["episodes"],
        "30M": select_from_tuning(r30, rules=rules),
        "330M": select_from_tuning(r330, rules=rules),
        "pooled_all6": select_from_tuning(r30 + r330, rules=rules),
    }
    path = args.output / "selection_summary.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"wrote {path}", flush=True)
    for stage in ("30M", "330M", "pooled_all6"):
        print(f"=== {stage} (intact OG={summary[stage]['intact']['other_good']:.4f}) ===")
        for vkey, info in summary[stage]["variants"].items():
            ov = info["best_overall"]
            b1 = info["best_block1"]
            print(
                f"  {vkey:32s} best=({ov['site_name']}, lam={ov['strength']:g}) "
                f"score={ov['score']:.4f} [G->B={ov['gb']:.3f} B->G={ov['bg']:.3f} OG={ov['other_good']:.3f}] | "
                f"block1=lam={b1['strength']:g} score={b1['score']:.4f} "
                f"[G->B={b1['gb']:.3f} B->G={b1['bg']:.3f} OG={b1['other_good']:.3f}]"
            )


def run_confirm(args) -> None:
    sel_path = args.selection or (args.output / "selection_summary.json")
    selection = json.loads(sel_path.read_text())
    variants = build_confirm_variants(selection, args.update)
    mapping, params, env, spec, provenance = load_verified(args.agent, args.update)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"confirm_agent{args.agent}_update{args.update}.json"
    state = (
        json.loads(path.read_text())
        if path.exists()
        else dict(
            mode="confirm",
            rules=selection.get("rules", ["site_clamp"]),
            agent=args.agent,
            update=args.update,
            run=mapping["source_run"],
            continuation_run=mapping["continuation_run"],
            seed_index=mapping["seed"],
            checkpoint_sha256=provenance["sha256"],
            checkpoint_steps=provenance["lifetime_steps"],
            fit_seed=CONFIRM_FIT_SEED,
            fit_episodes=args.fit_episodes,
            eval_seed=CONFIRM_EVAL_SEED,
            episodes=args.episodes,
            variant_meta=variants,
            revision=bp.revision(bp.ROOT),
            harness_revision=bp.revision(bp.ROOT.parents[2] / "rl-harness"),
            cells={},
        )
    )
    fitted = cf.fit(spec, env, params, args.fit_episodes, CONFIRM_FIT_SEED)
    state["fit"] = dict(
        rows=fitted["rows"],
        r2=fitted["r2"],
        encoder_diagnostics=encoder_diagnostics(fitted),
    )
    start = time.time()
    for rock in range(env.k):
        for good, direction in DIRECTIONS:
            for name, meta in variants.items():
                key = f"{rock}|{direction}|{name}"
                if key in state["cells"]:
                    continue
                state["cells"][key] = eval_variant(
                    spec, env, params, fitted, rock, bool(good), meta, args.episodes, CONFIRM_EVAL_SEED
                )
            path.write_text(json.dumps(state, allow_nan=False) + "\n")
            print(
                f"[confirm a{args.agent} u{args.update}] rock {rock} {direction} done {time.time() - start:.0f}s",
                flush=True,
            )
    print(f"complete {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("tune", "select", "confirm"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--agent", type=int)
    parser.add_argument("--update", type=int, choices=(29, 316))
    parser.add_argument("--rules", default="site_clamp")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--tune-dir", type=Path)
    parser.add_argument("--fit-episodes", type=int, default=512)
    parser.add_argument("--episodes", type=int)
    args = parser.parse_args()
    if args.mode == "select":
        run_select(args)
    elif args.mode == "tune":
        if args.agent is None or args.update is None:
            raise ValueError("--agent and --update are required for tune")
        args.episodes = 512 if args.episodes is None else args.episodes
        run_tune(args)
    elif args.mode == "confirm":
        if args.agent is None or args.update is None:
            raise ValueError("--agent and --update are required for confirm")
        args.episodes = 1024 if args.episodes is None else args.episodes
        run_confirm(args)


if __name__ == "__main__":
    main()
