"""Source revisions and data locations for the persistent-nuisance studies."""

from pathlib import Path

PROFILES = {
    "v2": {
        "source_commit": "33498f64",
        "ladder": "belief_quotient_persistent_nuisance_v2_jax_temp15_2026_11",
        "reward_factors": "reward_factors_persistent_nuisance_v2_jax_temp15_ctx32_2026_11",
        "data_dir": Path(__file__).parent,
    },
    "eps02": {
        "source_commit": "b3db18a1",
        "ladder": "belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11",
        "reward_factors": "reward_factors_persistent_nuisance_eps02_jax_temp15_ctx32_2026_11",
        "data_dir": Path(__file__).parent.parent / "persistent_nuisance_eps02",
    },
}
