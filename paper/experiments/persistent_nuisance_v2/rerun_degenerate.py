"""Re-score flagged degenerate ladder fits on fresh rollout samples, retaining every raw score."""

from __future__ import annotations

import argparse
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
import platform

from reprobe import checkpoint, coarse_filter, fit_score, flatten, read, runtime, write
from studies import PROFILES

import numpy as np

FRESH_KEYS = tuple(range(1000, 1010))
ROWS, WARMUP = (60000, 80000), 64
METHOD = "median of 10 independent fresh fit/test rollout samples; same unconstrained affine ridge 1e-6"
AUDIT = "degenerate_fit_reruns.json"

# Why eight ladder scores are replaced, and how
# ---------------------------------------------
# Eight early on-policy probe scores, at three seed/checkpoint pairs, had 1-R² > 1:
#   Full-State Quotient seed 47, step 19,922,944: belief 57.3 archived / 249.0 CPU, rho 113.1, delta 256.0
#   Trivial Quotient    seed 52, step 19,922,944: rho 2.08, delta 10.6, c[B] 1.88 (c[B] is not plotted)
#   Full-State Quotient seed 51, step 0:          rho 1.18, delta 1.16
# At these checkpoints the greedy policy takes one action in more than 99.7% of steps. The previous
# action is a network input, so the few test rows whose context window holds a different action
# (35-109 of 80,000) lie outside the fitting distribution and the nearly unregularized probe
# extrapolates. Those rows carry 75-99.9% of the squared error; excluding them gives 0.11-0.39.
# The original-sample scores reproduce across machines, so this is a property of the rollout
# sample and not a platform quirk.
#
# Each flagged score is replaced by the median over ten independent fresh fit/test rollout samples
# of the same checkpoint (FRESH_KEYS), scored by the same unconstrained affine ridge probe; the
# medians are 0.14-0.37. Predictions are never clipped or projected. Raw scores stay in the
# snapshots, and degenerate_fit_reruns.json keeps all ten errors and the diagnostics above.
#
# Caveats: the screen uses held-out error retrospectively; flagged points are a ten-sample median
# while every other point is a single sample; and one or two of the ten fresh samples per
# checkpoint again exceed one for some target. Only the first two of 102 checkpoints are touched,
# so later-training results do not depend on this.


def candidates(archives, probes):
    selected = {}
    for family, data in archives.items():
        if family != "ladder":
            continue
        targets = ("belief",)
        for condition, record in data["conditions"].items():
            for seed, run in record["seeds"].items():
                rows = {r["checkpoint_step"]: r for r in probes[family]["conditions"][condition]["seeds"][seed]}
                for target in targets:
                    for index, error in enumerate(run["errors"][target]):
                        if error > 1:
                            key = (family, condition, seed, record["checkpoint_steps"][index], target)
                            selected.setdefault(key, []).append("archived")
                for step, row in rows.items():
                    for target in ("rho", "delta", "coarse_b"):
                        if target in row["scalars"] and row["scalars"][target]["error"] > 1:
                            key = (family, condition, seed, step, target)
                            selected.setdefault(key, []).append("cpu")
    return [{"family": f, "condition": c, "seed": int(s), "checkpoint_step": step,
             "target": target, "locations": locations}
            for (f, c, s, step, target), locations in sorted(selected.items())]


def rare_action_rows(observations, mode, context):
    """Decisions whose ``context``-step input window holds a previous action other than ``mode``."""
    observations = np.asarray(observations)
    if observations.ndim != 3 or context < 1:
        raise ValueError("expected complete episode prefixes and a positive context")
    odd = observations[..., 3:].argmax(-1) != mode
    odd[:, 0] = False
    window = odd.copy()
    for lag in range(1, min(context, odd.shape[1])):
        window[:, lag:] |= odd[:, :-lag]
    return window


def sample(jax, rollout, spec, process, params, key, length):
    return [{name: np.asarray(raw[name]) for name in ("obs", "action", "belief", "embedding")}
            for raw in (rollout(spec, process, params, k, -(-n // (length - WARMUP)), length)
                        for k, n in zip(jax.random.split(key), ROWS))]


def target_rows(raw, rows, name, process):
    if name == "coarse_b":
        return flatten(coarse_filter(raw["obs"], process)[..., None], WARMUP, rows)
    belief = flatten(raw["belief"], WARMUP, rows)
    return {"belief": belief, "rho": belief[:, 2:3], "delta": belief[:, 0:1] - belief[:, 1:2]}[name]


def score(raw, name, process):
    features = [flatten(r["embedding"], WARMUP, n) for r, n in zip(raw, ROWS)]
    targets = [target_rows(r, n, name, process) for r, n in zip(raw, ROWS)]
    return fit_score(*features, *targets) + (targets[1],)


def diagnose(raw, name, process, context):
    counts = [np.bincount(r["action"].ravel(), minlength=3).tolist() for r in raw]
    masks = [flatten(rare_action_rows(r["obs"], int(np.argmax(counts[0])), context), WARMUP, n)
             for r, n in zip(raw, ROWS)]
    metrics, predicted, target = score(raw, name, process)
    squared = np.square(predicted - target).sum(1)
    clean = target[~masks[1]]
    return metrics["error"], {
        "action_counts_fit_test": counts,
        "rare_action_window_rows_fit_test": [int(m.sum()) for m in masks],
        "rare_action_window_sse_share": float(squared[masks[1]].sum() / squared.sum()),
        "top_test_row_sse_share": float(squared.max() / squared.sum()),
        "error_excluding_rare_action_window_rows": float(
            squared[~masks[1]].sum() / np.square(clean - clean.mean(0)).sum())}


def rerun(source, scratch, archives, probes, selected):
    from experiments.belief_quotient_history_jax_2026_11.continuation import load_params
    from experiments.belief_quotient_history_jax_2026_11.env import make_process
    from experiments.belief_quotient_history_jax_2026_11.models import ModelSpec

    jax, rollout, _ = runtime()
    grouped = {}
    for row in selected:
        grouped.setdefault((row["family"], row["condition"], str(row["seed"]), row["checkpoint_step"]), []).append(row)
    results = []
    with jax.default_matmul_precision("highest"):
        for (family, condition, seed, step), entries in grouped.items():
            record = archives[family]["conditions"][condition]
            run = record["seeds"][seed]
            recipe = read(source / run["results_path"] / "resolved_recipe.json")
            path, digest = checkpoint({"source": str(source), "scratch": str(scratch), "run_id": run["run_id"],
                                       "results_path": run["results_path"], "step": step})
            spec = ModelSpec(**recipe["model"])
            params = load_params(path, spec)
            process = make_process(**recipe["process"])
            length = recipe["training"]["episode_length"]
            root = jax.random.PRNGKey(int(seed))
            original = sample(jax, rollout, spec, process, params, jax.random.fold_in(root, 2), length)
            fresh = [sample(jax, rollout, spec, process, params, jax.random.fold_in(root, k), length)
                     for k in FRESH_KEYS]
            old = next(r for r in probes[family]["conditions"][condition]["seeds"][seed]
                       if r["checkpoint_step"] == step)
            if old["checkpoint_sha256"] != digest:
                raise ValueError("checkpoint hash differs from original CPU campaign")
            for entry in entries:
                target = entry["target"]
                reproduced, diagnosis = diagnose(original, target, recipe["process"], spec.context_len)
                cpu_error = old["scalars"][target]["error"]
                if not np.isclose(cpu_error, reproduced, rtol=1e-3):
                    raise ValueError(f"original CPU score not reproduced: {entry}")
                errors = [score(raw, target, recipe["process"])[0]["error"] for raw in fresh]
                archived = run["errors"].get(target)
                results.append({**entry, "run_id": run["run_id"], "checkpoint_sha256": digest,
                                "archived_error": archived[record["checkpoint_steps"].index(step)] if archived else None,
                                "cpu_error": cpu_error, "reproduced_error": reproduced,
                                "original_sample": diagnosis, "fresh_errors": errors,
                                "error": float(np.median(errors)), "method": METHOD})
                print(condition, seed, step, target, "cpu", cpu_error, "reproduced", reproduced,
                      "fresh median", results[-1]["error"], flush=True)
    return results


def apply_reruns(archives, probes, rows):
    archives, probes = deepcopy(archives), deepcopy(probes)
    for row in rows:
        family, condition, seed = row["family"], row["condition"], str(row["seed"])
        target, step = row["target"], row["checkpoint_step"]
        if len(row["fresh_errors"]) != len(FRESH_KEYS) or row["error"] != float(np.median(row["fresh_errors"])):
            raise ValueError("replacement is not the median of the fixed fresh samples")
        for location in row["locations"]:
            if location == "archived":
                record = archives[family]["conditions"][condition]
                run = record["seeds"][seed]
                original = run["errors"][target][record["checkpoint_steps"].index(step)]
                destination = run.setdefault("replaced_degenerate_fit", {}).setdefault(target, {})
                key = str(step)
            else:
                run = next(r for r in probes[family]["conditions"][condition]["seeds"][seed]
                           if r["checkpoint_step"] == step)
                original = run["scalars"][target]["error"]
                destination = run.setdefault("replaced_degenerate_fit", {})
                key = target
            if original <= 1 or original != row[f"{location}_error"]:
                raise ValueError("replacement does not match a flagged original score")
            destination[key] = {"original_error": original, "error": row["error"],
                                "raw_archived_error": row["archived_error"], "raw_cpu_error": row["cpu_error"],
                                "method": row["method"], "audit": AUDIT}
    return archives, probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--study", choices=PROFILES, default="eps02")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    profile = PROFILES[args.study]
    data = profile["data_dir"]
    archives = {f: read(data / f"{f}_trajectories.json") for f in ("ladder", "reward_factors")}
    probes = {f: read(data / f"{f}_reprobes.json") for f in archives}
    if any(a["source"]["git_commit"] != profile["source_commit"] for a in archives.values()):
        raise ValueError("snapshot source revision differs")
    rows = rerun(args.source, args.scratch, archives, probes, candidates(archives, probes))
    write(data / AUDIT, {
        "source_commit": profile["source_commit"],
        "selection_rule": "original plotted on-policy error > 1; includes all applicable coarse targets",
        "replacement_rule": METHOD,
        "selection_warning": "retrospective test-error screening; flagged points are a ten-sample median, all others a single sample",
        "fit_rows": ROWS[0], "test_rows": ROWS[1], "warmup": WARMUP, "matmul_precision": "highest",
        "original_sample_key": "split(fold_in(PRNGKey(seed), 2))",
        "fresh_sample_keys": [f"split(fold_in(PRNGKey(seed), {k}))" for k in FRESH_KEYS],
        "runtime": {"platform": platform.platform(), "machine": platform.machine(),
                    **{name: version(name) for name in ("jax", "jaxlib", "numpy")}},
        "replacements": rows})
    if args.apply:
        updated_a, updated_p = apply_reruns(archives, probes, rows)
        for family in archives:
            for suffix, old, new in (("trajectories", archives, updated_a), ("reprobes", probes, updated_p)):
                if old[family] != new[family]:
                    write(data / f"{family}_{suffix}.json", new[family])


if __name__ == "__main__":
    main()
