"""Snapshot the completed PR #231 decoding campaign without loading checkpoints."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess

from studies import PROFILES

SOURCE_COMMIT = "33498f64"
LADDER = "belief_quotient_persistent_nuisance_v2_jax_temp15_2026_11"
FACTORS = "reward_factors_persistent_nuisance_v2_jax_temp15_ctx32_2026_11"
STUDIES = {
    "ladder": (LADDER, {
        "variant_1": "Trivial Quotient",
        "variant_2": "Reward-State Quotient",
        "variant_3": "Full-State Quotient",
    }, ("belief",), "post_final_layer_norm"),
    "reward_factors": (FACTORS, {
        "reward_both": "Joint Reward",
        "reward_factor_1": "Marginal Reward",
    }, ("factor_1", "factor_2", "joint"), "pre_final_layer_norm"),
}


def snapshot(source: Path, family: str, profile: str = "eps02") -> dict:
    study, labels, targets, representation = STUDIES[family]
    study = PROFILES[profile].get(family, study)
    conditions = {}
    for condition, label in labels.items():
        leaf = Path("experiments") / study / f"{condition}_transformer"
        seeds = {}
        common_steps = None
        for directory in sorted((source / leaf / "results").glob("*")):
            recipe = json.loads((directory / "resolved_recipe.json").read_text())
            summary = json.loads((directory / "condition_summary.json").read_text())
            manifest = json.loads((directory / "run_manifest.json").read_text())
            seed = str(recipe["seed"])
            if seed in seeds:
                raise ValueError(f"duplicate seed {seed}: {leaf}")
            if (manifest["status"] != "completed" or recipe["smoke"]
                    or recipe["representation"] != representation):
                raise ValueError(f"unexpected run provenance: {directory}")
            reports = summary["checkpoint_reports"]
            steps = [row["checkpoint_step"] for row in reports]
            if len(steps) != 102 or steps != [19922944 * i for i in range(102)]:
                raise ValueError(f"unexpected checkpoint grid: {directory}")
            if common_steps is not None and common_steps != steps:
                raise ValueError(f"unaligned checkpoints: {directory}")
            common_steps = steps
            errors = {target: [1.0 - row["targets"][target]["r_squared"]
                               for row in reports] for target in targets}
            if any(not math.isfinite(x) or x <= 0
                   for values in errors.values() for x in values):
                raise ValueError(f"nonpositive or nonfinite error: {directory}")
            seeds[seed] = {
                "run_id": directory.name,
                "results_path": str(leaf / "results" / directory.name),
                "experiment_commit": manifest["git"]["commit"],
                "errors": errors,
                "greedy_reward_per_step": [row["policy"]["reward_per_step"]
                                           for row in reports],
                "greedy_reward_components_per_step": [
                    row["policy"]["reward_components_per_step"] for row in reports],
            }
        if sorted(map(int, seeds)) != list(range(42, 57)):
            raise ValueError(f"expected exactly seeds 42–56: {leaf}")
        conditions[condition] = {"label": label, "checkpoint_steps": common_steps,
                                 "seeds": dict(sorted(seeds.items(), key=lambda x: int(x[0])))}
    return {
        "schema_version": 1,
        "source": {"repository": "Al-does/alex-rl-experiments",
                   "git_commit": PROFILES[profile]["source_commit"], "study": study},
        "metric": "1 - r_squared, computed separately per seed/checkpoint/target",
        "representation": representation,
        "probe": {"policy_mode": "greedy", "train_rows": 60000, "test_rows": 80000,
                  "warmup": 64, "ridge": 1e-6},
        "reward_protocol": "Greedy held-out probe rows after per-episode warmup; not full-episode training returns",
        "conditions": conditions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--study", choices=PROFILES, default="eps02")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    revision = subprocess.check_output(
        ["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True).strip()
    expected = PROFILES[args.study]["source_commit"]
    if not revision.startswith(expected):
        raise ValueError(f"expected source {expected}, found {revision}")
    output_dir = args.output_dir or PROFILES[args.study]["data_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    for family in STUDIES:
        payload = snapshot(args.source, family, args.study)
        path = output_dir / f"{family}_trajectories.json"
        path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
        print(f"wrote {path}: {len(payload['conditions'])} conditions × 15 seeds × 102 checkpoints")


if __name__ == "__main__":
    main()
