"""Audit saved protocols, greedy rewards and numerical quotient applicability."""

import argparse
import json
from pathlib import Path

import numpy as np

from reprobe import lumped_model, write
from snapshot import snapshot
from studies import PROFILES


def quotient_audit(process):
    transitions = np.asarray(process["transitions"], dtype=float)
    emission = np.asarray(process["emission"], dtype=float)
    coarse_t = np.stack([transitions[:, :, :2].sum(2), transitions[:, :, 2]], axis=-1)
    coarse_e = np.stack([emission[:, :2].sum(1), emission[:, 2]], axis=-1)
    gaps = np.abs(coarse_t[:, 0] - coarse_t[:, 1]).max(1)
    result = {"transition_class_gaps_by_action": gaps.tolist(),
              "coarsened_emission_gap": float(np.abs(coarse_e[0] - coarse_e[1]).max())}
    try:
        lumped_model(process)
    except ValueError as error:
        result.update(applicable=False, reason=str(error))
    else:
        result.update(applicable=True)
    return result


def reward_audit(values):
    seeds = sorted(values, key=int)
    rewards = np.asarray([values[seed] for seed in seeds], dtype=float)
    if len(rewards) < 2 or not np.isfinite(rewards).all():
        raise ValueError("expected at least two finite seed rewards")
    mean, sd = float(rewards.mean()), float(rewards.std(ddof=1))
    return {"mean": mean, "sample_sd": sd, "minimum": float(rewards.min()),
            "maximum": float(rewards.max()), "per_seed": values,
            "low_reward_seeds": [seed for seed, value in zip(seeds, rewards) if value < mean - 3 * sd]}


def audit(source, profile):
    report = {"source_commit": PROFILES[profile]["source_commit"], "conditions": {},
              "low_reward_rule": "below condition mean minus three sample SDs; descriptive, not an optimality test"}
    for family in ("ladder", "reward_factors"):
        data = snapshot(source, family, profile)
        for condition, record in data["conditions"].items():
            values, quotients = {}, []
            for seed, run in record["seeds"].items():
                path = source / run["results_path"]
                manifest = json.loads((path / "run_manifest.json").read_text())
                recipe = json.loads((path / "resolved_recipe.json").read_text())
                summary = json.loads((path / "condition_summary.json").read_text())
                if manifest["remote_artifacts"]["status"] != "completed" or not manifest["remote_artifacts"]["canonical_manifest_key"]:
                    raise ValueError(f"incomplete B2 upload: {path}")
                if recipe.get("continued_from") is not None:
                    raise ValueError(f"unexpected continuation: {path}")
                for row in summary["checkpoint_reports"]:
                    expected = {"policy_mode": "greedy", "probe_ridge": 1e-6,
                                "train_rows": 60000, "test_rows": 80000, "warmup": 64,
                                "representation": "embedding" if family == "ladder" else "residual"}
                    if any(row[key] != value for key, value in expected.items()):
                        raise ValueError(f"unexpected saved probe protocol: {path}")
                values[seed] = run["greedy_reward_per_step"][-1]
                if family == "ladder":
                    quotients.append(quotient_audit(recipe["process"]))
            if quotients and any(result != quotients[0] for result in quotients):
                raise ValueError(f"quotient model differs across seeds: {condition}")
            report["conditions"][condition] = {
                "label": record["label"], "study": data["source"]["study"],
                "n_runs": len(values), "seeds": sorted(map(int, values)),
                "checkpoint_count": len(record["checkpoint_steps"]),
                "final_step": record["checkpoint_steps"][-1],
                "checkpoint_spacing": 19922944, "representation": data["representation"],
                "statuses": {"training": "completed", "b2_upload": "completed"},
                "reward": reward_audit(values),
                **({"quotient": quotients[0]} if quotients else {})}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--study", choices=PROFILES, default="eps02")
    args = parser.parse_args()
    report = audit(args.source, args.study)
    write(PROFILES[args.study]["data_dir"] / "study_audit.json", report)
    for result in report["conditions"].values():
        reward = result["reward"]
        print(f"{result['label']}: {result['n_runs']} complete runs; greedy reward "
              f"{reward['mean']:.8f} +/- {reward['sample_sd']:.8f}; low seeds {reward['low_reward_seeds']}")
        if "quotient" in result:
            print(f"  quotient: {result['quotient']}")


if __name__ == "__main__":
    main()
