import jax.numpy as jnp
import numpy as np
import pytest

from experiments.rocksample_jax_2026_10 import belief_steering_cf as cf
from experiments.rocksample_jax_2026_10 import belief_steering_haufe_flip as hf


def _synthetic_fitted(seed=0, d=16, k=7):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(cf.SITES, d, k))
    b = rng.normal(size=(cf.SITES, k)) * 0.1
    plain = rng.normal(size=(cf.SITES, k, d))
    nuis = rng.normal(size=(cf.SITES, k, d))
    return dict(
        decoder=dict(prob=w),
        offset=dict(prob=b),
        encoder=dict(plain_prob=plain, nuisance_prob=nuis),
    )


def test_flip_intervention_is_direction_agnostic_and_matches_formula():
    fitted = _synthetic_fitted(seed=7)
    rock, site, lam = 2, 1, 1.5
    iv_good = hf.haufe_intervention(
        fitted, rock, variant="nuisance_prob_cal", site=site, strength=lam, flip=True, good=True
    )
    iv_bad = hf.haufe_intervention(
        fitted, rock, variant="nuisance_prob_cal", site=site, strength=lam, flip=True, good=False
    )
    iv_none = hf.haufe_intervention(
        fitted, rock, variant="nuisance_prob_cal", site=site, strength=lam, flip=True
    )
    for key in iv_good:
        np.testing.assert_array_equal(np.asarray(iv_good[key]), np.asarray(iv_bad[key]))
        np.testing.assert_array_equal(np.asarray(iv_good[key]), np.asarray(iv_none[key]))

    rng = np.random.default_rng(11)
    h = rng.normal(size=16).astype(np.float32)
    d_vec = np.asarray(iv_good["d"][site])
    b_val = float(iv_good["b"][site])
    e_vec = np.asarray(iv_good["e"][site])
    before = float(h @ d_vec + b_val)
    delta = lam * (1.0 - 2.0 * before) * e_vec
    expected_after = before + lam * (1.0 - 2.0 * before)
    actual_after = float((h + delta) @ d_vec + b_val)
    np.testing.assert_allclose(actual_after, expected_after, atol=1e-4)

    # Zero push at the 0.5 prior
    h_prior = h + ((0.5 - before) / float(d_vec @ d_vec)) * d_vec
    before_prior = float(h_prior @ d_vec + b_val)
    assert abs(before_prior - 0.5) < 1e-5
    np.testing.assert_allclose(lam * (1.0 - 2.0 * before_prior) * e_vec, 0.0, atol=1e-5)


def test_encoder_variants_calibration_and_orthogonality():
    fitted = _synthetic_fitted(seed=13)
    w = fitted["decoder"]["prob"]
    plain = hf.encoder_matrix(fitted, "plain_prob_uncal")
    nuis_u = hf.encoder_matrix(fitted, "nuisance_prob_uncal")
    nuis_c = hf.encoder_matrix(fitted, "nuisance_prob_cal")

    np.testing.assert_array_equal(plain, fitted["encoder"]["plain_prob"])
    np.testing.assert_array_equal(nuis_u, fitted["encoder"]["nuisance_prob"])
    for s in range(cf.SITES):
        np.testing.assert_allclose(nuis_c[s] @ w[s], np.eye(7), atol=1e-10)
        assert not np.allclose(nuis_u[s] @ w[s], np.eye(7))

    iv_ctrl = hf.haufe_intervention(
        fitted, 3, variant="plain_prob_uncal", site=2, strength=1.25, flip=True, control=True
    )
    for s in range(cf.SITES):
        null_s = np.asarray(iv_ctrl["null"][s])
        np.testing.assert_allclose(np.linalg.norm(null_s), 1.0, atol=1e-5)
        np.testing.assert_allclose(null_s @ w[s], 0.0, atol=1e-5)


def test_selection_rule_picks_best_overall_and_best_block1():
    def cell(target, og_num, og_den=100, ob_num=1, ob_den=100):
        return dict(
            episodes=100,
            target=target,
            other_good_counts=[og_num, og_den],
            other_bad_counts=[ob_num, ob_den],
            readout_target=target,
            shift_norm=[5.0, 6.0, 7.0, 8.0],
            checks=3.0,
            exit=0.95,
            mean_return=35.0,
        )

    cells = {}
    for rock in range(7):
        cells[f"{rock}|Good→Bad|intact"] = cell(0.98, 98)
        cells[f"{rock}|Bad→Good|intact"] = cell(0.01, 98)
        for enc in hf.ENCODER_VARIANTS:
            for site in range(cf.SITES):
                for lam in hf.LAMBDA_GRID:
                    name = hf.tune_variant_name(enc, site, lam)
                    gb, bg, og = 0.30, 0.50, 95
                    if enc == "plain_prob_uncal" and site == 2 and lam == 1.5:
                        gb, bg, og = 0.05, 0.85, 97
                    if enc == "plain_prob_uncal" and site == 0 and lam == 2.0:
                        gb, bg, og = 0.10, 0.75, 96
                    cells[f"{rock}|Good→Bad|{name}"] = cell(gb, og)
                    cells[f"{rock}|Bad→Good|{name}"] = cell(bg, og)

    sel = hf.select_from_tuning([dict(cells=cells)])
    plain = sel["variants"]["plain_prob_uncal"]
    assert plain["best_overall"]["site"] == 2
    assert plain["best_overall"]["strength"] == 1.5
    assert plain["best_block1"]["site"] == 0
    assert plain["best_block1"]["strength"] == 2.0
    np.testing.assert_allclose(plain["best_overall"]["score"], (0.85 - 0.05) - 0.01, atol=1e-9)
    np.testing.assert_allclose(plain["best_block1"]["score"], (0.75 - 0.10) - 0.02, atol=1e-9)


def test_verify_checkpoint_sha256_rejects_mismatch():
    hf.verify_checkpoint_sha256(0, 29, hf.EXPECTED_CHECKPOINT_SHA256[(0, 29)])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        hf.verify_checkpoint_sha256(0, 29, "0" * 64)


def test_seed_disjointness_between_tune_and_confirm():
    assert {hf.TUNE_FIT_SEED, hf.TUNE_EVAL_SEED} == {41101, 61307}
    assert {hf.CONFIRM_FIT_SEED, hf.CONFIRM_EVAL_SEED} == {77003, 88019}
    assert {hf.TUNE_FIT_SEED, hf.TUNE_EVAL_SEED}.isdisjoint(
        {hf.CONFIRM_FIT_SEED, hf.CONFIRM_EVAL_SEED}
    )


def test_update_marginals_jax_matches_reference():
    import jax
    from envs.rocksample.belief import update_marginals
    from experiments.rocksample_jax_2026_10 import env as rs

    env = rs.RockSampleParams.from_instance(5, 7)
    rocks = np.asarray(env.rocks)
    rng = np.random.default_rng(123)
    key = jax.random.key(42)
    for _ in range(20):
        key, rk = jax.random.split(key)
        _, state = rs.reset(env, rk)
        m_ref = np.full(env.k, 0.5, dtype=np.float64)
        m_jax = jnp.full(env.k, 0.5, dtype=jnp.float32)
        for _ in range(40):
            action = int(rng.integers(0, env.num_actions))
            key, sk = jax.random.split(key)
            out = rs.step(env, sk, state, jnp.int32(action))
            if bool(out.terminated):
                break
            m_ref = update_marginals(
                m_ref,
                rocks=rocks,
                position=np.asarray(state.rover),
                action=action,
                symbol=int(out.state.symbol),
                half_efficiency_distance=env.half_efficiency_distance,
            )
            m_jax = hf.update_marginals_jax(
                m_jax,
                state.rover,
                jnp.int32(action),
                out.state.symbol,
                env,
            )
            np.testing.assert_allclose(np.asarray(m_jax), m_ref, atol=1e-5)
            state = out.state


def test_multi_rule_selection_and_confirm_variants():
    def cell(target, og_num, og_den=100, ob_num=1, ob_den=100):
        return dict(
            episodes=100,
            target=target,
            other_good_counts=[og_num, og_den],
            other_bad_counts=[ob_num, ob_den],
            readout_target=target,
            shift_norm=[5.0, 6.0, 7.0, 8.0],
            checks=3.0,
            exit=0.95,
            mean_return=35.0,
        )

    rules = hf.BAYES_RULES
    cells = {}
    for rock in range(7):
        cells[f"{rock}|Good→Bad|intact"] = cell(0.98, 98)
        cells[f"{rock}|Bad→Good|intact"] = cell(0.01, 98)
        for rule in rules:
            for enc in hf.ENCODER_VARIANTS:
                for site in range(cf.SITES):
                    for lam in hf.LAMBDA_GRID:
                        name = hf.tune_variant_name(enc, site, lam, rule=rule)
                        gb, bg, og = 0.25, 0.55, 95
                        if rule == "bayes_add" and enc == "nuisance_prob_cal" and site == 1 and lam == 1.25:
                            gb, bg, og = 0.05, 0.80, 97
                        if rule == "bayes_clamp" and enc == "nuisance_prob_cal" and site == 0 and lam == 1.5:
                            gb, bg, og = 0.08, 0.78, 96
                        cells[f"{rock}|Good→Bad|{name}"] = cell(gb, og)
                        cells[f"{rock}|Bad→Good|{name}"] = cell(bg, og)

    sel_stage = hf.select_from_tuning([dict(cells=cells)], rules=rules)
    assert sel_stage["variants"]["bayes_add:nuisance_prob_cal"]["best_overall"]["site"] == 1
    assert sel_stage["variants"]["bayes_add:nuisance_prob_cal"]["best_overall"]["strength"] == 1.25
    assert sel_stage["variants"]["bayes_clamp:nuisance_prob_cal"]["best_overall"]["site"] == 0
    assert sel_stage["variants"]["bayes_clamp:nuisance_prob_cal"]["best_overall"]["strength"] == 1.5

    full_sel = {"rules": list(rules), "30M": sel_stage, "330M": sel_stage, "pooled_all6": sel_stage}
    confirm_vars = hf.build_confirm_variants(full_sel, 29)
    assert "bayes_add_nuisance_prob_cal_block2_lam1.25" in confirm_vars
    assert "control_bayes_add_nuisance_prob_cal_block2_lam1.25" in confirm_vars
    assert confirm_vars["bayes_add_nuisance_prob_cal_block2_lam1.25"]["rule"] == "bayes_add"
    assert "bayes_clamp_nuisance_prob_cal_block1_lam1.5" in confirm_vars
    assert confirm_vars["bayes_clamp_nuisance_prob_cal_block1_lam1.5"]["rule"] == "bayes_clamp"
    assert "legacy_clamp" in confirm_vars
    assert "steer_rank128" in confirm_vars
