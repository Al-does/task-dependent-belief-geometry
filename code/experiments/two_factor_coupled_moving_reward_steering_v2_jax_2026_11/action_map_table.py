"""Known-state action table of the long-run (``discounted``) moving-reward map."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import jax
import numpy as np

from experiments.two_factor_coupled_moving_reward_steering_v2_jax_2026_11 import steering
from experiments.two_factor_moved_reward_steering_v2_jax_2026_11 import steering as base

SOURCE_STUDY = "reward_factors_persistent_nuisance_eps02_jax_temp15_ctx32_2026_11"
ACTION_LABELS = ("noop", "positive", "negative")
TIE_TOLERANCE = 1e-9
OUTPUT = steering.STUDY_DIR / "results" / "moving_action_map.json"


def _ranges(optimal: np.ndarray, argmax: np.ndarray) -> list[dict]:
    """Maximal inclusive step ranges with a constant action set and argmax."""
    rows = [{"optimal": [ACTION_LABELS[k] for k in np.flatnonzero(o)], "argmax": ACTION_LABELS[a]}
            for o, a in zip(optimal, argmax)]
    starts = [0] + [t for t in range(1, len(rows)) if rows[t] != rows[t - 1]]
    return [{"steps": [a, b - 1], **rows[a]} for a, b in zip(starts, starts[1:] + [len(rows)])]


def table() -> dict:
    source = np.asarray(steering.source_process(SOURCE_STUDY).transitions, np.float64)
    q = steering.q_tables("moving", "discounted")  # [t, joint state, joint action]
    gap = q.max(2, keepdims=True) - q
    tied = gap <= TIE_TOLERANCE
    in_factor = np.eye(3, dtype=int)[base.ACTION_TABLE]  # [joint action, factor, factor action]
    optimal = (np.einsum("tsa,afk->tsfk", tied, in_factor) > 0).reshape(-1, 3, 3, 2, 3)
    argmax = base.ACTION_TABLE[q.argmax(2)].reshape(-1, 3, 3, 2)
    # Axis 1 is the factor-1 state and axis 2 the factor-2 state: put the other factor first.
    by_factor = [(np.moveaxis(optimal[..., f, :], 2 - f, 1), np.moveaxis(argmax[..., f], 2 - f, 1))
                 for f in range(2)]
    independent = [bool((o == o[:, :1]).all() and (a == a[:, :1]).all()) for o, a in by_factor]
    maps = {f"factor_{f + 1}": {f"state_{s + 1}": _ranges(o[:, 0, s], a[:, 0, s]) for s in range(3)}
            for f, (o, a) in enumerate(by_factor)}
    switches = {name: sorted({r["steps"][0] for rows in states.values() for r in rows[1:]})
                for name, states in maps.items()}
    boundaries = list(range(steering.PERIOD, steering.HORIZON, steering.PERIOD))
    return {
        "reward": "moving", "action_map": "discounted", "gamma": steering.GAMMA,
        "horizon": steering.HORIZON, "period": steering.PERIOD, "source_study": SOURCE_STUDY,
        "source_transitions_match_q_table": bool(np.array_equal(
            source / source.sum(2, keepdims=True), steering.joint_transitions())),
        "conventions": {
            "q": "Q_t(s,a) = r_t(s) + gamma * sum_s' T_a(s,s') max_a' Q_{t+1}(s',a'); Q_horizon = 0",
            "steps": "inclusive [first, last]; the action at step t moves the state paid at t + 1",
            "states": "manuscript names (code index + 1); the other factor is in state 1",
            "optimal": "factor components of joint actions within tie_tolerance of max_a Q_t(s,a)",
            "argmax": "factor component of np.argmax_a Q_t(s,a) (first maximum in ACTION_PAIRS order)",
        },
        "joint_action_order": [[ACTION_LABELS[k] for k in pair] for pair in base.ACTION_TABLE],
        "tie_tolerance": TIE_TOLERANCE,
        "tie_gaps": {"largest_tied": float(f"{gap[tied].max():.3g}"),
                     "smallest_untied": float(f"{gap[~tied].min():.3g}")},
        "argmax_unchanged_in_float32": bool((q.astype(np.float32).argmax(2) == q.argmax(2)).all()),
        "factor_1_action_independent_of_factor_2_state": independent[0],
        "factor_2_action_independent_of_factor_1_state": independent[1],
        "independence_check": "optimal set and argmax equal across all 3 states of the other factor "
                              "at every step and own state",
        **maps,
        "switch_steps": switches,
        "factor_2_reward_switch_steps": boundaries,
        "factor_2_switch_lead_steps": [b - max(t for t in switches["factor_2"] if t <= b)
                                       for b in boundaries],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = table() | {"provenance": {
        "experiment": base._git(steering.STUDY_DIR), "python": platform.python_version(),
        "jax": jax.__version__, "numpy": np.__version__}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
