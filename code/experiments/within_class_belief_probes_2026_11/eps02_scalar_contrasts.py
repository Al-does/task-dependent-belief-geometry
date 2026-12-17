"""Paired trained-minus-matched-init contrasts for belief, rho and delta from the stored eps02 report."""

import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from .eps02_metrics import values
from .metrics import seed_mean_intervals

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/"results/ladder_eps02_within_class.json"
OUTPUT = ROOT/"results/ladder_eps02_within_class_scalar_contrasts.json"
STUDY = "belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11"
TARGETS = {"belief": ("within_trained", "within_matched_init"), "rho": ("rho", "rho_matched_init"),
           "delta": ("delta", "delta_matched_init")}
COLUMNS = ("matched_init", "trained", "difference")


def contrasts(report):
    conditions, belief_error, stored_error = {}, 0., 0.
    for variant, group in report["aggregates"].items():
        stored = group["all_seed_descriptive"]
        runs = [r for r in report["runs"] if r["study"] == STUDY and str(r["variant"]) == variant]
        if [r["seed"] for r in runs] != stored["seeds"]:
            raise ValueError("primary-study runs do not match the stored aggregate seeds")
        rows = [values(r) for r in runs]
        targets = {}
        for target, (trained, matched) in TARGETS.items():
            before, after = [np.asarray([row[key] for row in rows], float) for key in (matched, trained)]
            summaries = [seed_mean_intervals(column[:, None], n=stored["n_resamples"], seed=stored["bootstrap_seed"])
                         for column in (before, after, after-before)]
            targets[target] = {name: {"mean": summary["mean"][0], "ci95": summary["ci95"][0]}
                               for name, summary in zip(COLUMNS, summaries)}
            targets[target] |= {"positive_seeds": int(np.sum(after-before > 0)), "n_seeds": len(rows)}
            keys = (matched, trained, "final_minus_matched_init")[:3 if target == "belief" else 2]
            errors = [float(np.max(np.abs(np.subtract(
                          [stored["metrics"][key]["mean"], *stored["metrics"][key]["ci95"]],
                          [targets[target][name]["mean"], *targets[target][name]["ci95"]]))))
                      for key, name in zip(keys, COLUMNS)]
            stored_error = max(stored_error, *errors)
            if target == "belief":
                belief_error = max(belief_error, errors[2])
                if targets[target]["positive_seeds"] != stored["positive_final_minus_matched_init"]:
                    raise ValueError("positive-seed count differs from the stored aggregate")
        conditions[variant] = {"condition": group["condition"], "seeds": stored["seeds"],
                               "within_class_eligible_seeds": group["within_class_eligible"]["n_seeds"],
                               "n_resamples": stored["n_resamples"], "bootstrap_seed": stored["bootstrap_seed"],
                               "targets": targets}
    return {"schema_version": 1, "study": STUDY, "conditions": conditions,
            "validation": {"belief_difference_mean_ci95_max_abs_error": belief_error,
                           "stored_mean_ci95_max_abs_error": stored_error}}


def build():
    data = SOURCE.read_bytes()
    return contrasts(json.loads(data)) | {
        "input": {"path": str(SOURCE.relative_to(ROOT)), "sha256": hashlib.sha256(data).hexdigest()},
        "protocol": {"values": "eps02_metrics.values per run: pooled within-greedy-action-class held-out R2 of full_h probes; trained=final, matched_init=init encoder on final-policy histories; difference=trained-matched_init within training seed",
            "seeds": "all primary-study training seeds per condition in stored run order (all_seed_descriptive); cont4b runs excluded; within_class_eligible_seeds counts multi-class finals, one-class scores are global accessibility",
            "bootstrap": "metrics.seed_mean_intervals with the stored n_resamples and bootstrap_seed: numpy default_rng(seed).integers(n_seeds, size=(n_resamples, n_seeds)) whole-training-seed resamples with replacement, equal weight per seed, identical resample indices for matched_init, trained and their paired difference; mean per resample; np.quantile [.025, .975] percentile interval",
            "positive_seeds": "training seeds with per-seed difference > 0",
            "validation": "max absolute error of recomputed means and ci95 against stored all_seed_descriptive metrics: belief_difference is final_minus_matched_init; stored_mean_ci95 also covers trained and matched_init of all three targets"},
        "versions": {"python": platform.python_version(), "numpy": np.__version__}}


def main():
    result = build()
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")
    for group in result["conditions"].values():
        for target, t in group["targets"].items():
            d = t["difference"]
            print(f"{group['condition']:22s} {target:6s} {t['matched_init']['mean']:.6f} -> {t['trained']['mean']:.6f} "
                  f"{d['mean']:+.6f} [{d['ci95'][0]:+.6f}, {d['ci95'][1]:+.6f}] {t['positive_seeds']}/{t['n_seeds']}")
    print("Wrote", OUTPUT, result["validation"])


if __name__ == "__main__":
    main()
