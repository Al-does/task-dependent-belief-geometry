"""Global activation PCA and twin-difference SVD diagnostic for RockSample r7.

Reproduces the PC and counterfactual twin-difference SVD audit across all six
verified upper-plateau RockSample r7 checkpoints (agents 0-2 at update 29 / 30M
steps and update 316 / 330M steps, fit seed 77003, held-out eval seed 79031,
512 episodes per split).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np

from experiments.rocksample_jax_2026_10 import belief_probe as bp
from experiments.rocksample_jax_2026_10 import belief_steering as bs
from experiments.rocksample_jax_2026_10 import belief_steering_cf as cf
from experiments.rocksample_jax_2026_10 import belief_steering_continuation as continuation
from experiments.rocksample_jax_2026_10 import belief_steering_intention as intent
from experiments.rocksample_jax_2026_10 import env as rs
from experiments.rocksample_jax_2026_10 import model as tm

FIT_SEED = 77003
TEST_SEED = 79031
SITE_NAMES = ("block1", "block2", "block3", "final_norm")


def effective_rank(sv: np.ndarray) -> float:
    """Participation ratio (sum s^2)^2 / sum(s^4)."""
    e = sv.astype(np.float64) ** 2
    s = e.sum()
    if s <= 0:
        return 0.0
    return float((s * s) / (e * e).sum())


def orth_basis(mat: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Orthonormal rows spanning the row space of ``mat`` (shape (m, d))."""
    if mat.ndim == 1:
        mat = mat[None, :]
    _, s, vt = np.linalg.svd(mat.astype(np.float64), full_matrices=False)
    if len(s) == 0 or s[0] <= 0:
        return np.zeros((0, mat.shape[1]), dtype=np.float64)
    keep = s > s[0] * tol
    return vt[keep]


def subspace_overlap(u: np.ndarray, v: np.ndarray) -> float:
    """Mean squared projection of orthonormal rows of ``u`` onto row space of ``v``."""
    if u.ndim == 1:
        n = np.linalg.norm(u)
        if n <= 0:
            return 0.0
        u = (u / n)[None, :]
    if v.ndim == 1:
        n = np.linalg.norm(v)
        if n <= 0:
            return 0.0
        v = (v / n)[None, :]
    if u.shape[0] == 0 or v.shape[0] == 0:
        return 0.0
    return float(((u @ v.T) ** 2).sum() / u.shape[0])


def vector_overlap(vec: np.ndarray, basis: np.ndarray) -> float:
    """Fraction of squared norm of ``vec`` lying in row space of orthonormal ``basis``."""
    n2 = float((vec ** 2).sum())
    if n2 <= 0 or basis.shape[0] == 0:
        return 0.0
    return float(((basis @ vec) ** 2).sum() / n2)


def pearson_abs(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ac = a - a.mean()
    bc = b - b.mean()
    denom = np.linalg.norm(ac) * np.linalg.norm(bc)
    if denom <= 1e-12:
        return 0.0
    return float(abs((ac @ bc) / denom))


def linear_r2(x_fit: np.ndarray, y_fit: np.ndarray, x_test: np.ndarray, y_test: np.ndarray) -> float:
    w, b = bs.affine(x_fit, y_fit)
    pred = x_test @ w + b
    yt = np.asarray(y_test, dtype=np.float64)
    denom = float(((yt - yt.mean(axis=0)) ** 2).sum())
    if denom <= 1e-12:
        return 0.0
    num = float(((pred - yt) ** 2).sum())
    return float(1.0 - num / denom)


def linear_acc(x_fit: np.ndarray, y_fit: np.ndarray, x_test: np.ndarray, y_test: np.ndarray, classes: int) -> float:
    model = intent.classifier(x_fit, y_fit, classes)
    pred = intent.predict(model, x_test)
    return float((pred == y_test).mean())


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def collect_split(spec, env, params, episodes: int, seed: int) -> dict:
    rows = bp.collect(spec, env, params, params, episodes=episodes, key_seed=seed)
    data = bp.targets(rows, env)
    valid = rows["valid"]
    h = np.asarray(bs.replay(spec, params, rows["obs"]))[valid].astype(np.float64)
    logits_jax, values_jax = tm.heads(params, h[:, -1].astype(np.float32))
    logits = np.asarray(logits_jax, dtype=np.float64)
    values = np.asarray(values_jax, dtype=np.float64)
    probs = softmax(logits)

    n, horizon = valid.shape
    pos = rows["position"]
    picked = ((rows["action"] == 4)[:, :, None] & valid[:, :, None]
              & np.all(pos[:, :, None] == np.asarray(env.rocks), axis=-1))
    next_rock, lead = intent.next_sample(picked)
    sampled = cf.sampled_history(rows, env)
    time_arr = np.broadcast_to(np.arange(horizon), (n, horizon))
    prev_action = np.full((n, horizon), env.num_actions)
    prev_action[:, 1:] = rows["action"][:, :-1]
    sym_idx = cf.symbol_index(env)
    sym_oh = rows["obs"][:, :, sym_idx:sym_idx + rs.NUM_SYMBOLS]
    sym_id = sym_oh.argmax(axis=-1)
    nuisance = bs.nuisance_features(rows, env)

    return dict(
        rows=rows,
        data=data,
        valid=valid,
        h=h,
        logits=logits,
        values=values,
        probs=probs,
        pos_xy=pos[valid].astype(np.float64),
        time=time_arr[valid].astype(np.float64),
        sampled=sampled[valid].astype(np.float64),
        sampled_3d=sampled,
        n_sampled=sampled[valid].sum(axis=-1).astype(np.float64),
        next_rock=next_rock[valid],
        lead=lead[valid],
        prev_action=prev_action[valid],
        symbol=sym_id[valid],
        nuisance=nuisance,
    )


def analyze_checkpoint(agent: int, update: int, episodes: int) -> dict:
    mapping = continuation.mappings()[agent]
    params, env, spec, provenance = continuation.load(mapping, update)

    fit_s = collect_split(spec, env, params, episodes, FIT_SEED)
    test_s = collect_split(spec, env, params, episodes, TEST_SEED)

    w_v = np.asarray(params["value"]["w"], dtype=np.float64).reshape(-1)
    w_pi_basis = orth_basis(np.asarray(params["policy"]["w"], dtype=np.float64).T)

    # Precompute twin replays for all 7 rocks on fit and test splits
    per_rock = []
    u4_by_site = {name: [] for name in SITE_NAMES}
    u1_by_site = {name: [] for name in SITE_NAMES}

    for rock in range(env.k):
        # Fit split twin
        chk_fit_3d = fit_s["rows"]["obs"][:, :, cf.check_index(env, rock)] > 0.5
        gate_fit = chk_fit_3d & ~fit_s["sampled_3d"][:, :, rock]
        hcf_fit = np.asarray(
            bs.replay(spec, params, cf.flip_symbols(fit_s["rows"]["obs"], gate_fit, env))
        )[fit_s["valid"]].astype(np.float64)
        dh_fit = hcf_fit - fit_s["h"]
        rel_fit = fit_s["data"].relevant[:, rock]
        chk_fit = chk_fit_3d[fit_s["valid"]]
        oth_fit = rel_fit & ~chk_fit
        logits_cf_fit, v_cf_fit = tm.heads(params, hcf_fit[:, -1].astype(np.float32))
        dV_fit = np.asarray(v_cf_fit, dtype=np.float64) - fit_s["values"]
        dLogits_fit = np.asarray(logits_cf_fit, dtype=np.float64) - fit_s["logits"]

        # Test split twin
        chk_test_3d = test_s["rows"]["obs"][:, :, cf.check_index(env, rock)] > 0.5
        gate_test = chk_test_3d & ~test_s["sampled_3d"][:, :, rock]
        hcf_test = np.asarray(
            bs.replay(spec, params, cf.flip_symbols(test_s["rows"]["obs"], gate_test, env))
        )[test_s["valid"]].astype(np.float64)
        dh_test = hcf_test - test_s["h"]
        rel_test = test_s["data"].relevant[:, rock]
        chk_test = chk_test_3d[test_s["valid"]]
        oth_test = rel_test & ~chk_test
        logits_cf_test, v_cf_test = tm.heads(params, hcf_test[:, -1].astype(np.float32))
        logits_cf_test = np.asarray(logits_cf_test, dtype=np.float64)
        probs_cf_test = softmax(logits_cf_test)
        dV_test = np.asarray(v_cf_test, dtype=np.float64) - test_s["values"]
        dLogits_test = logits_cf_test - test_s["logits"]
        dTV_test = 0.5 * np.abs(probs_cf_test - test_s["probs"]).sum(axis=-1)
        dLogits_norm_test = np.linalg.norm(dLogits_test, axis=-1)

        # Target correlates on test relevant rows
        m_test = test_s["data"].marginals[rel_test, rock]
        dm_test = 1.0 - 2.0 * m_test
        dl_test = -2.0 * cf.logit(m_test)
        sgn_test = np.where(dm_test >= 0.0, 1.0, -1.0)
        is_chk = chk_test[rel_test].astype(np.float64)
        is_nonchk = (1.0 - is_chk)
        rock_pos = np.asarray(env.rocks[rock], dtype=np.float64)
        at_rock = np.all(test_s["pos_xy"][rel_test] == rock_pos, axis=-1).astype(np.float64)
        chk_count_3d = np.cumsum(chk_test_3d.astype(np.float64), axis=1)
        chk_count = chk_count_3d[test_s["valid"]][rel_test]

        corr_targets = {
            "delta_m": dm_test,
            "delta_logit": dl_test,
            "delta_V": dV_test[rel_test],
            "sgn_delta_TV": sgn_test * dTV_test[rel_test],
            "sgn_delta_logits_norm": sgn_test * dLogits_norm_test[rel_test],
            "sgn_is_check": sgn_test * is_chk,
            "sgn_is_noncheck": sgn_test * is_nonchk,
            "sgn_at_rock": sgn_test * at_rock,
            "sgn_V": sgn_test * test_s["values"][rel_test],
            "is_check": is_chk,
            "is_noncheck": is_nonchk,
            "at_rock": at_rock,
            "check_count": chk_count,
            "pos_x": test_s["pos_xy"][rel_test, 0],
            "pos_y": test_s["pos_xy"][rel_test, 1],
            "time": test_s["time"][rel_test],
        }

        dm_fit = 1.0 - 2.0 * fit_s["data"].marginals[:, rock]
        sgn_fit = np.where(dm_fit >= 0.0, 1.0, -1.0)

        rock_sites = {}
        for s_idx, s_name in enumerate(SITE_NAMES):
            _, sv_all, vt_all = np.linalg.svd(dh_fit[rel_fit, s_idx], full_matrices=False)
            _, sv_oth, vt_oth = np.linalg.svd(dh_fit[oth_fit, s_idx], full_matrices=False)
            e_all = sv_all ** 2
            e_all /= e_all.sum()
            e_oth = sv_oth ** 2
            e_oth /= e_oth.sum()
            cum_all = np.cumsum(e_all)
            cum_oth = np.cumsum(e_oth)

            u4_all = vt_all[:4]
            u4_oth = vt_oth[:4]
            u4_by_site[s_name].append(u4_all)
            u1_by_site[s_name].append(vt_all[:1])

            # Check vs non-check mean twin direction cosine (signed by dm_i)
            chk_mask_fit = rel_fit & chk_fit
            mean_chk = (sgn_fit[chk_mask_fit, None] * dh_fit[chk_mask_fit, s_idx]).mean(axis=0)
            mean_oth = (sgn_fit[oth_fit, None] * dh_fit[oth_fit, s_idx]).mean(axis=0)
            cos_co = float(
                (mean_chk @ mean_oth)
                / max(np.linalg.norm(mean_chk) * np.linalg.norm(mean_oth), 1e-12)
            )

            # Predict dV and dLogits from top-k SV projections
            z_fit = dh_fit[rel_fit, s_idx] @ vt_all[:8].T
            z_test = dh_test[rel_test, s_idx] @ vt_all[:8].T
            r2_dv = {}
            r2_dlog = {}
            for k in (1, 2, 4, 8):
                r2_dv[str(k)] = linear_r2(z_fit[:, :k], dV_fit[rel_fit], z_test[:, :k], dV_test[rel_test])
                r2_dlog[str(k)] = linear_r2(z_fit[:, :k], dLogits_fit[rel_fit], z_test[:, :k], dLogits_test[rel_test])

            # Per-SV1..SV4 diagnostics on held-out test split
            svs = []
            for k_sv in range(4):
                zk = z_test[:, k_sv]
                zk2 = zk ** 2
                chk_e = float(zk2[is_chk > 0.5].sum() / max(zk2.sum(), 1e-12))
                corrs = {name: pearson_abs(zk, arr) for name, arr in corr_targets.items()}
                svs.append(dict(
                    sv=k_sv + 1,
                    var_frac_all=float(e_all[k_sv]),
                    check_token_energy_frac=chk_e,
                    corrs=corrs,
                ))

            site_info = dict(
                cum_var_all_1_2_4_8=[float(cum_all[k - 1]) for k in (1, 2, 4, 8)],
                cum_var_other_1_2_4_8=[float(cum_oth[k - 1]) for k in (1, 2, 4, 8)],
                eff_rank_all=effective_rank(sv_all),
                eff_rank_other=effective_rank(sv_oth),
                overlap_all4_vs_other4=subspace_overlap(u4_all, u4_oth),
                cos_check_vs_noncheck_mean=cos_co,
                r2_delta_V_from_sv=r2_dv,
                r2_delta_logits_from_sv=r2_dlog,
                svs=svs,
            )
            if s_name == "final_norm":
                site_info["value_head_frac_in_U4"] = vector_overlap(w_v, u4_all)
                site_info["policy_head_overlap_U4"] = subspace_overlap(u4_all, w_pi_basis)
            rock_sites[s_name] = site_info

        per_rock.append(dict(
            rock=rock,
            n_rel=int(rel_test.sum()),
            frac_check=float(is_chk.mean()),
            sites=rock_sites,
        ))

    # Cross-rock overlap & union of all 7 rock U4 subspaces
    cross_rock_overlap = {}
    for s_name in SITE_NAMES:
        pair_ovs = []
        for i in range(env.k):
            for j in range(i + 1, env.k):
                pair_ovs.append(subspace_overlap(u4_by_site[s_name][i], u4_by_site[s_name][j]))
        info = dict(mean=float(np.mean(pair_ovs)), min=float(np.min(pair_ovs)), max=float(np.max(pair_ovs)))
        if s_name == "final_norm":
            union_basis = orth_basis(np.vstack(u4_by_site[s_name]))
            info["union_rank"] = int(union_basis.shape[0])
            info["value_head_frac_in_union_U4"] = vector_overlap(w_v, union_basis)
            info["policy_head_overlap_union_U4"] = subspace_overlap(w_pi_basis, union_basis)
        cross_rock_overlap[s_name] = info

    # Part B: Global PCA & Subspace Overlap
    global_pca = {}
    lead2_fit = fit_s["lead"] >= 2
    lead2_test = test_s["lead"] >= 2

    for s_idx, s_name in enumerate(SITE_NAMES):
        hf = fit_s["h"][:, s_idx]
        ht = test_s["h"][:, s_idx]
        mu = hf.mean(axis=0)
        hfc = hf - mu
        htc = ht - mu
        _, sv_g, vt_g = np.linalg.svd(hfc, full_matrices=False)
        e_g = sv_g ** 2
        e_g /= e_g.sum()
        cum_g = np.cumsum(e_g)

        zf_all = hfc @ vt_g.T
        zt_all = htc @ vt_g.T

        topk_metrics = {}
        for k in (1, 4, 8, 16, 32, 64, 128):
            zf = zf_all[:, :k]
            zt = zt_all[:, :k]
            topk_metrics[str(k)] = dict(
                var_explained=float(cum_g[k - 1]),
                r2_value=linear_r2(zf, fit_s["values"], zt, test_s["values"]),
                r2_logits=linear_r2(zf, fit_s["logits"], zt, test_s["logits"]),
                r2_beliefs=linear_r2(zf, fit_s["data"].marginals, zt, test_s["data"].marginals),
                r2_pos_xy=linear_r2(zf, fit_s["pos_xy"], zt, test_s["pos_xy"]),
                r2_time=linear_r2(zf, fit_s["time"], zt, test_s["time"]),
                r2_sampled=linear_r2(zf, fit_s["sampled"], zt, test_s["sampled"]),
                acc_next_rock_lead2=linear_acc(
                    zf[lead2_fit], fit_s["next_rock"][lead2_fit],
                    zt[lead2_test], test_s["next_rock"][lead2_test], env.k + 1
                ),
                acc_prev_action=linear_acc(zf, fit_s["prev_action"], zt, test_s["prev_action"], env.num_actions + 1),
                acc_symbol=linear_acc(zf, fit_s["symbol"], zt, test_s["symbol"], rs.NUM_SYMBOLS),
            )

        pc_individual = []
        for i in range(8):
            zf1 = zf_all[:, i:i + 1]
            zt1 = zt_all[:, i:i + 1]
            sc = zt_all[:, i]
            bel_corrs = [pearson_abs(sc, test_s["data"].marginals[:, r]) for r in range(env.k)]
            pc_individual.append(dict(
                pc=i + 1,
                var_frac=float(e_g[i]),
                corr_value=pearson_abs(sc, test_s["values"]),
                corr_time=pearson_abs(sc, test_s["time"]),
                corr_pos_x=pearson_abs(sc, test_s["pos_xy"][:, 0]),
                corr_pos_y=pearson_abs(sc, test_s["pos_xy"][:, 1]),
                corr_n_sampled=pearson_abs(sc, test_s["n_sampled"]),
                max_corr_belief=float(max(bel_corrs)),
                r2_value_1d=linear_r2(zf1, fit_s["values"], zt1, test_s["values"]),
                r2_logits_1d=linear_r2(zf1, fit_s["logits"], zt1, test_s["logits"]),
                r2_beliefs_1d=linear_r2(zf1, fit_s["data"].marginals, zt1, test_s["data"].marginals),
            ))

        # Fit variable probes & Haufe encoders on fit split
        plain_enc, _ = bs.affine(fit_s["data"].marginals, hf)  # (7, 128)
        nuis_enc = bs.nuisance_encoder(fit_s["data"].marginals, fit_s["nuisance"], hf)  # (7, 128)

        probe_bases = {
            "global_top4_pc": vt_g[:4],
            "global_top8_pc": vt_g[:8],
            "global_top16_pc": vt_g[:16],
            "global_top32_pc": vt_g[:32],
            "belief_probe_7d": orth_basis(bs.affine(hf, fit_s["data"].marginals)[0].T),
            "value_probe_1d": orth_basis(bs.affine(hf, fit_s["values"])[0]),
            "time_probe_1d": orth_basis(bs.affine(hf, fit_s["time"])[0]),
            "pos_probe_2d": orth_basis(bs.affine(hf, fit_s["pos_xy"])[0].T),
            "sampled_probe_7d": orth_basis(bs.affine(hf, fit_s["sampled"])[0].T),
            "logits_probe_11d": orth_basis(bs.affine(hf, fit_s["logits"])[0].T),
        }

        mode_subspaces = {
            "twin4": u4_by_site[s_name],
            "twin1": u1_by_site[s_name],
            "plain_enc": [plain_enc[r] for r in range(env.k)],
            "nuis_enc": [nuis_enc[r] for r in range(env.k)],
        }
        overlap_table = {}
        for mode, subs in mode_subspaces.items():
            overlap_table[mode] = {}
            for target_name, target_basis in probe_bases.items():
                overlap_table[mode][target_name] = float(
                    np.mean([subspace_overlap(u, target_basis) for u in subs])
                )

        global_pca[s_name] = dict(
            eff_rank=effective_rank(sv_g),
            topk_metrics=topk_metrics,
            pc_individual=pc_individual,
            overlap_table=overlap_table,
        )

    return dict(
        agent=agent,
        update=update,
        run=mapping["source_run"],
        seed_index=mapping["seed"],
        sha256=provenance["sha256"],
        fit_seed=FIT_SEED,
        test_seed=TEST_SEED,
        episodes=episodes,
        n_fit_rows=int(fit_s["valid"].sum()),
        n_test_rows=int(test_s["valid"].sum()),
        cross_rock_overlap=cross_rock_overlap,
        per_rock=per_rock,
        global_pca=global_pca,
    )


def print_summary(results: list[dict]) -> None:
    ks = ("1", "2", "4", "8")
    for upd in (29, 316):
        sub = [d for d in results if d["update"] == upd]
        if not sub:
            continue
        print(f"================ UPDATE {upd} (3 agents x 7 rocks = 21 pairs) ================")
        for site in SITE_NAMES:
            cum = np.mean([r["sites"][site]["cum_var_all_1_2_4_8"] for d in sub for r in d["per_rock"]], axis=0)
            cum_oth = np.mean([r["sites"][site]["cum_var_other_1_2_4_8"] for d in sub for r in d["per_rock"]], axis=0)
            er_all = np.mean([r["sites"][site]["eff_rank_all"] for d in sub for r in d["per_rock"]])
            er_oth = np.mean([r["sites"][site]["eff_rank_other"] for d in sub for r in d["per_rock"]])
            ov_ao = np.mean([r["sites"][site]["overlap_all4_vs_other4"] for d in sub for r in d["per_rock"]])
            cos_co = np.mean([r["sites"][site]["cos_check_vs_noncheck_mean"] for d in sub for r in d["per_rock"]])
            xrock = np.mean([d["cross_rock_overlap"][site]["mean"] for d in sub])
            dv_r = [round(float(np.mean([r["sites"][site]["r2_delta_V_from_sv"][k] for d in sub for r in d["per_rock"]])), 3) for k in ks]
            dl_r = [round(float(np.mean([r["sites"][site]["r2_delta_logits_from_sv"][k] for d in sub for r in d["per_rock"]])), 3) for k in ks]
            print(f"Site {site:10s}: cumVar_all={[round(float(x),3) for x in cum]} er={er_all:.2f} | cumVar_oth={[round(float(x),3) for x in cum_oth]} er_oth={er_oth:.2f} | ov(all4,oth4)={ov_ao:.3f} | cos(chk,nonchk)={cos_co:.3f} | crossRockU4={xrock:.3f}")
            print(f"   R2(dV from SV 1,2,4,8)={dv_r} | R2(dLogits)={dl_r}")
            if site == "final_norm":
                vh = np.mean([r["sites"][site]["value_head_frac_in_U4"] for d in sub for r in d["per_rock"]])
                ph = np.mean([r["sites"][site]["policy_head_overlap_U4"] for d in sub for r in d["per_rock"]])
                vh_u = np.mean([d["cross_rock_overlap"][site]["value_head_frac_in_union_U4"] for d in sub])
                print(f"   final_norm exact heads: frac(||w_V||^2 in U4)={vh:.3f} (union7={vh_u:.3f}) | U4 overlap with W_pi(11d)={ph:.3f}")
        for site in ("block1", "final_norm"):
            print(f"  [{site} per-SV correlations]")
            for k_sv in range(4):
                svs = [r["sites"][site]["svs"][k_sv] for d in sub for r in d["per_rock"]]
                vf = np.mean([s["var_frac_all"] for s in svs])
                chk_e = np.mean([s["check_token_energy_frac"] for s in svs])
                frac_chk = np.mean([r["frac_check"] for d in sub for r in d["per_rock"]])
                keys = list(svs[0]["corrs"].keys())
                mean_c = {k: float(np.mean([s["corrs"][k] for s in svs])) for k in keys}
                top = sorted(mean_c.items(), key=lambda x: -x[1])[:6]
                top_str = ", ".join(f"{k}={v:.3f}" for k, v in top)
                print(f"    SV{k_sv+1} (var={vf:.3f}, chkE={chk_e:.3f} vs rowFrac={frac_chk:.3f}): {top_str}")
        print(f"\n--- PART B: Global PCA & Subspace Overlap (update {upd}) ---")
        for site in ("block1", "final_norm"):
            er_g = np.mean([d["global_pca"][site]["eff_rank"] for d in sub])
            print(f"  [{site}] global eff_rank={er_g:.2f}")
            for k in ("1", "4", "8", "16", "32", "64", "128"):
                m = {
                    f: float(np.mean([d["global_pca"][site]["topk_metrics"][k][f] for d in sub]))
                    for f in ("var_explained", "r2_value", "r2_logits", "r2_beliefs", "r2_pos_xy",
                              "r2_time", "r2_sampled", "acc_next_rock_lead2", "acc_prev_action", "acc_symbol")
                }
                print(f"    top-{int(k):3d}: var={m['var_explained']:.3f} | V={m['r2_value']:.3f} | logits={m['r2_logits']:.3f} | bel={m['r2_beliefs']:.3f} | pos={m['r2_pos_xy']:.3f} | t={m['r2_time']:.3f} | samp={m['r2_sampled']:.3f} | nextR={m['acc_next_rock_lead2']:.3f}")
            print(f"  [{site}] Subspace overlap of steering directions with global PCs & variable probes:")
            for mode in ("twin4", "twin1", "plain_enc", "nuis_enc"):
                ov = {
                    f: float(np.mean([d["global_pca"][site]["overlap_table"][mode][f] for d in sub]))
                    for f in ("global_top4_pc", "global_top8_pc", "belief_probe_7d",
                              "value_probe_1d", "time_probe_1d", "pos_probe_2d", "sampled_probe_7d")
                }
                print(f"    {mode:9s}: PC4={ov['global_top4_pc']:.3f} PC8={ov['global_top8_pc']:.3f} bel={ov['belief_probe_7d']:.3f} V={ov['value_probe_1d']:.3f} t={ov['time_probe_1d']:.3f} pos={ov['pos_probe_2d']:.3f} samp={ov['sampled_probe_7d']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/rocksample_jax_2026_10/results/pc_diagnostic_r7_20261122/results.json"),
    )
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--updates", type=int, nargs="+", default=[29, 316])
    parser.add_argument("--agents", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    start = time.time()
    results = []
    for update in args.updates:
        for agent in args.agents:
            t0 = time.time()
            res = analyze_checkpoint(agent, update, args.episodes)
            results.append(res)
            print(f"agent {agent} update {update} done in {time.time() - t0:.1f}s (total {time.time() - start:.1f}s)", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"saved {args.output}")
    print_summary(results)


if __name__ == "__main__":
    main()
