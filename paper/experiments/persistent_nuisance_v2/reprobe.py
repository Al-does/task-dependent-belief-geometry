"""Resumable, CPU-only PN2 scalar probes and frozen-history controls."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial, lru_cache
import hashlib
from importlib.metadata import version
import json
import multiprocessing
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "TF_NUM_INTRAOP_THREADS",
             "TF_NUM_INTEROP_THREADS"):
    os.environ[name] = "1"
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

import numpy as np

from studies import PROFILES

VERSION = "pn2-reprobe-v2-grouped-cv"
DATA = Path(__file__).parent.parent / "persistent_nuisance_eps02"


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")
    temporary.replace(path)


def selected_indices(stride):
    return sorted(set(range(0, 102, stride)) | {1, 2, 3, 4, 101})


def representative_seed(snapshot):
    ranks = {}
    for condition, record in snapshot["conditions"].items():
        ordered = sorted(record["seeds"], key=lambda s: record["seeds"][s]["errors"]["belief"][-1])
        ranks[condition] = {s: i for i, s in enumerate(ordered)}
    seeds = set.intersection(*(set(r) for r in ranks.values()))
    def key(s):
        distances = [abs(r[s] - (len(r) - 1) / 2) for r in ranks.values()]
        return max(distances), sum(distances), int(s)
    return int(min(seeds, key=key)), ranks


def lumped_model(process):
    emission = np.asarray(process["emission"], dtype=np.float64)
    transitions = np.asarray(process["transitions"], dtype=np.float64)
    e = np.stack([emission[:, :2].sum(1), emission[:, 2]], axis=-1)
    t = np.stack([transitions[:, :, :2].sum(2), transitions[:, :, 2]], axis=-1)
    if not np.allclose(t[:, 0], t[:, 1], atol=1e-8, rtol=0):
        raise ValueError("not strongly lumpable over states 1 and 2")
    if not np.allclose(e[0], e[1], atol=1e-8, rtol=0):
        raise ValueError("coarsened emissions differ")
    initial = np.asarray(process["initial"], dtype=np.float64)
    return np.array([initial[:2].sum(), initial[2]]), e[[0, 2]], t[:, [0, 2]]


def coarse_filter(observations, process):
    """Complete episode prefixes; action is the preceding executed action."""
    initial, emission, transitions = lumped_model(process)
    tokens = observations[..., :3].argmax(-1)
    actions = observations[..., 3:].argmax(-1)
    belief = np.broadcast_to(initial, (len(observations), 2)).copy()
    out = np.empty(observations.shape[:2], dtype=np.float64)
    for t in range(observations.shape[1]):
        if t:
            belief = np.einsum("bi,bij->bj", belief, transitions[actions[:, t]])
        belief *= emission[:, (tokens[:, t] == 2).astype(int)].T
        belief /= belief.sum(1, keepdims=True)
        out[:, t] = belief[:, 1]
    return out


def modified_history(observations, kind, seed, lengths=None):
    if observations.ndim != 3 or observations.shape[1] < 2:
        raise ValueError("complete nonempty episode prefixes required")
    rng = np.random.default_rng(seed)
    if lengths is None:
        lengths = np.full(len(observations), observations.shape[1])
    valid = np.arange(observations.shape[1])[None, :] < np.asarray(lengths)[:, None]
    if kind == "shuffle_control":
        out = observations.copy()
        for i in range(len(out)):
            out[i, 1:lengths[i]] = observations[i, rng.permutation(np.arange(1, lengths[i]))]
        return out
    if kind != "random_input_control":
        raise ValueError(f"unknown control {kind}")
    out = observations.copy()
    reset = observations[:, 0]
    nonreset = valid.copy()
    nonreset[:, 0] = False
    pool = observations[nonreset]
    out[:, 0] = reset[rng.integers(len(reset), size=len(reset))]
    out[nonreset] = pool[rng.integers(len(pool), size=int(nonreset.sum()))]
    return out


@lru_cache(maxsize=1)
def runtime():
    import jax
    import jax.numpy as jnp
    from experiments.belief_quotient_history_jax_2026_11 import models
    from experiments.belief_quotient_history_jax_2026_11.probe import _probe_rollout

    @partial(jax.jit, static_argnums=(0, 3))
    def replay(spec, params, observations, site):
        carry = models.init_carry(spec, len(observations))
        def step(carry, inputs):
            t, obs = inputs
            _, residual, embedding, carry = models.step(spec, params, carry, obs, t)
            return carry, embedding if site == "embedding" else residual
        _, features = jax.lax.scan(step, carry, (jnp.arange(observations.shape[1]), jnp.swapaxes(observations, 0, 1)))
        return jnp.swapaxes(features, 0, 1)
    return jax, _probe_rollout, replay


def flatten(value, warmup, rows):
    v = np.asarray(value)[:, warmup:]
    return v.reshape(-1, *v.shape[2:])[:rows]


def fit_score(x, z, y, target):
    from analysis.probes.linear import fit_affine_probe, global_mse_metrics, r2_score
    weight, bias = fit_affine_probe(x, y, ridge=1e-6)
    predicted = np.asarray(z, dtype=np.float64) @ weight + bias
    metrics = global_mse_metrics(predicted, target)
    metrics["r_squared"] = r2_score(predicted, target)
    metrics["error"] = 1 - metrics["r_squared"]
    return metrics, predicted


def fit_control(x, z, y, target, groups, seed):
    from analysis.probes.controls import fit_grouped_affine, score_prediction
    weight, bias, fit = fit_grouped_affine(x, y, groups, seed=seed)
    score = score_prediction(np.asarray(z) @ weight + bias, target)
    return {"mse": score["mse"], "target_variance": score["target_variance"],
            "global_mse_ratio": score["normalized_mse"], "r_squared": score["r_squared"],
            "error": score["normalized_mse"], "n_evaluated": score["n_evaluated"],
            "fit": fit}


def control_fit_seed(family, seed, target, control_index):
    if family == "ladder":
        return seed + control_index + 1
    return seed + {"factor_1": 1, "factor_2": 2}[target]


@lru_cache(maxsize=80)
def durable_manifest(source, results_path):
    from harness.storage.b2 import B2StorageConfig
    remote = read(Path(source) / results_path / "run_manifest.json")["remote_artifacts"]
    client = B2StorageConfig.from_env().s3_client()
    manifest = json.loads(client.get_object(Bucket=remote["bucket"], Key=remote["canonical_manifest_key"])["Body"].read())
    return client, remote["bucket"], {r["relative_path"]: r for r in manifest["files"]}


def checkpoint(task):
    client, bucket, files = durable_manifest(task["source"], task["results_path"])
    relative = f"checkpoints/step_{task['step']:010d}.npz"
    row = files[relative]
    path = Path(task["scratch"]) / "checkpoints" / task["run_id"] / Path(relative).name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(f".download-{os.getpid()}")
        client.download_file(bucket, row["key"], str(temporary))
        temporary.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != row["sha256"]:
        raise ValueError(f"checkpoint hash mismatch: {path}")
    return path, digest


def output_path(task):
    return Path(task["scratch"]) / "jobs_grouped_cv" / task["run_id"] / f"step_{task['step']:010d}.json"


def previous_primary(task):
    if task.get("source_commit", "33498f64") != "33498f64":
        return None
    path = Path(task["scratch"]) / "jobs" / task["run_id"] / f"step_{task['step']:010d}.json"
    if not path.exists():
        return None
    result = read(path)
    if result["version"] != "pn2-reprobe-v1":
        raise ValueError(f"incompatible primary cache: {path}")
    return result


def run_job(task):
    output = output_path(task)
    if output.exists():
        result = read(output)
        if result["version"] != VERSION:
            raise ValueError(f"incompatible cached result: {output}")
        if "source_commit" in task and result.get("source_commit", "33498f64") != task["source_commit"]:
            raise ValueError(f"cached source revision differs: {output}")
        return {"run_id": task["run_id"], "step": task["step"], "cached": True}
    started = time.perf_counter()
    jax, rollout, replay = runtime()
    from experiments.belief_quotient_history_jax_2026_11.continuation import load_params
    from experiments.belief_quotient_history_jax_2026_11.env import make_process
    from experiments.belief_quotient_history_jax_2026_11.models import ModelSpec
    from harness.seeding import child_seed_sequence, seed_sequence_to_int
    recipe = read(Path(task["source"]) / task["results_path"] / "resolved_recipe.json")
    spec = ModelSpec(**recipe["model"])
    process = make_process(**recipe["process"])
    path, digest = checkpoint(task)
    params = load_params(path, spec)
    site = "embedding" if task["family"] == "ladder" else "residual"
    seed = task["seed"]
    length = recipe["training"]["episode_length"]
    result = {"version": VERSION, "run_id": task["run_id"], "condition": task["condition"],
              "source_commit": task.get("source_commit", "33498f64"),
              "family": task["family"], "seed": seed, "checkpoint_step": task["step"],
              "checkpoint_sha256": digest, "representation": site,
              "cpu_affinity": sorted(os.sched_getaffinity(0)), "scalars": {}, "controls": {}}
    previous = previous_primary(task)
    if previous is not None:
        if previous["checkpoint_sha256"] != digest:
            raise ValueError("primary cache checkpoint hash differs")
        for name in ("scalars", "coarse_rho_test_max_abs_difference", "coarse_b_not_applicable",
                     "saved_belief_error", "belief_error_abs_difference", "simplex"):
            if name in previous:
                result[name] = previous[name]
        result["primary_reused_from"] = "pn2-reprobe-v1"
    with jax.default_matmul_precision("highest"):
        if task["family"] == "ladder" and previous is None:
            root = jax.random.fold_in(jax.random.PRNGKey(seed), 2)
            keys = jax.random.split(root)
            raw = [rollout(spec, process, params, key, -(-rows // (length - 64)), length)
                   for key, rows in zip(keys, (60000, 80000))]
            features = [flatten(r[site], 64, n) for r, n in zip(raw, (60000, 80000))]
            beliefs = [flatten(r["belief"], 64, n) for r, n in zip(raw, (60000, 80000))]
            targets = [{"belief": b, "rho": b[:, 2:3], "delta": b[:, 0:1] - b[:, 1:2]} for b in beliefs]
            try:
                lumped_model(recipe["process"])
            except ValueError as error:
                result["coarse_b_not_applicable"] = str(error)
            else:
                coarse = [flatten(coarse_filter(np.asarray(r["obs"]), recipe["process"])[..., None], 64, n)
                          for r, n in zip(raw, (60000, 80000))]
                for t, c in zip(targets, coarse):
                    t["coarse_b"] = c
                result["coarse_rho_test_max_abs_difference"] = float(np.max(np.abs(coarse[1] - targets[1]["rho"])))
                result["coarse_rho_test_mean_abs_difference"] = float(np.mean(np.abs(coarse[1] - targets[1]["rho"])))
                result["coarse_rho_test_rows"] = len(coarse[1])
            for name in targets[0]:
                metrics, predicted = fit_score(*features, targets[0][name], targets[1][name])
                result["scalars"][name] = metrics
                if name == "belief" and task.get("simplex"):
                    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(305,)))
                    indices = rng.choice(len(predicted), 20000, replace=False)
                    simplex = Path(task["simplex"])
                    simplex.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(simplex, exact=targets[1][name][indices], decoded=predicted[indices], indices=indices)
                    result["simplex"] = {"file": simplex.name, "point_count": 20000,
                                         "raw_predictions": True}
            result["saved_belief_error"] = task["saved_error"]
            result["belief_error_abs_difference"] = abs(result["scalars"]["belief"]["error"] - task["saved_error"])
            del raw, features, beliefs, targets

        control_rows, warmup = 20000, 128
        episodes = -(-control_rows // (length - warmup))
        lengths = np.full(episodes, length)
        lengths[-1] = warmup + control_rows - (episodes - 1) * (length - warmup)
        groups = np.repeat(np.arange(episodes), length - warmup)[:control_rows]
        streams = [jax.random.PRNGKey(seed_sequence_to_int(child_seed_sequence(seed, (k,)))) for k in (700, 701)]
        histories = [rollout(spec, process, params, key, episodes, length) for key in streams]
        observations = [np.asarray(r["obs"]) for r in histories]
        beliefs = [flatten(r["belief"], warmup, control_rows) for r in histories]
        if task["family"] == "ladder":
            targets = [{"belief": b} for b in beliefs]
        else:
            targets = [{"factor_1": b.reshape(-1, 3, 3).sum(2),
                        "factor_2": b.reshape(-1, 3, 3).sum(1)} for b in beliefs]
        del histories
        for control_index, name in enumerate(("shuffle_control", "random_input_control")):
            features = []
            for split in (0, 1):
                suffix = (control_index,) if split == 0 else (control_index, 1)
                control_seed = seed_sequence_to_int(child_seed_sequence(seed, suffix))
                modified = modified_history(observations[split], name, control_seed, lengths)
                features.append(flatten(replay(spec, params, modified, site), warmup, control_rows))
            result["controls"][name] = {target: fit_control(
                *features, targets[0][target], targets[1][target], groups,
                control_fit_seed(task["family"], seed, target, control_index))
                                        for target in targets[0]}
    result["wall_seconds"] = time.perf_counter() - started
    write(output, result)
    return {"run_id": task["run_id"], "step": task["step"], "wall_seconds": result["wall_seconds"], "cached": False}


def initialize(cpu_queue):
    os.sched_setaffinity(0, {cpu_queue.get()})


def worker_cpus(workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    cpus = sorted(os.sched_getaffinity(0))[:workers]
    if not cpus:
        raise ValueError("no CPUs available")
    return cpus


def tasks(source, scratch, stride, data_dir=DATA):
    ladder = read(data_dir / "ladder_trajectories.json")
    selected, ranks = representative_seed(ladder)
    jobs = []
    for family in ("ladder", "reward_factors"):
        snapshot = ladder if family == "ladder" else read(data_dir / "reward_factors_trajectories.json")
        for condition, record in snapshot["conditions"].items():
            for seed, run in record["seeds"].items():
                for index in selected_indices(stride):
                    task = {"source": str(source), "scratch": str(scratch), "family": family,
                            "source_commit": snapshot["source"]["git_commit"],
                            "condition": condition, "seed": int(seed), "run_id": run["run_id"],
                            "results_path": run["results_path"], "step": record["checkpoint_steps"][index]}
                    if family == "ladder":
                        task["saved_error"] = run["errors"]["belief"][index]
                        if int(seed) == selected and index == 101:
                            task["simplex"] = str(data_dir / f"simplex_{condition}_seed{seed}.npz")
                    jobs.append(task)
    return jobs, {"representative_seed": selected, "ranks": ranks}


def aggregate(jobs, selection, stride, data_dir=DATA):
    grouped = {"ladder": {}, "reward_factors": {}}
    results = []
    for task in jobs:
        if not output_path(task).exists():
            raise ValueError(f"missing output: {output_path(task)}")
        result = read(output_path(task))
        if result["version"] != VERSION:
            raise ValueError(f"incompatible cached result: {output_path(task)}")
        if "source_commit" in task and result.get("source_commit", "33498f64") != task["source_commit"]:
            raise ValueError(f"cached source revision differs: {output_path(task)}")
        results.append(result)
        condition = grouped[task["family"]].setdefault(task["condition"], {"seeds": {}})
        condition["seeds"].setdefault(str(task["seed"]), []).append(result)
    protocol = {"version": VERSION, "source_commit": jobs[0].get("source_commit", "33498f64"), "checkpoint_stride": stride,
                "checkpoint_indices": selected_indices(stride), "scalar_rows": [60000, 80000],
                "scalar_warmup": 64, "control_rows": [20000, 20000], "control_warmup": 128,
                "ridge": 1e-6, "matmul_precision": "highest", "simplex_selection": selection}
    protocol["runtime_versions"] = {name: version(name) for name in ("jax", "jaxlib", "numpy")}
    protocol["representation_sites"] = {"ladder": "post_final_layer_norm", "reward_factors": "pre_final_layer_norm"}
    protocol["control_probe_selection"] = {"method": "grouped_svd_cutoff_cv", "folds": 5,
        "rconds": [1e-12, 1e-8, 1e-4, 1e-2], "groups": "complete training episodes",
        "fit_seed_offsets": {"ladder_shuffle": 1, "ladder_random": 2, "factor_1": 1, "factor_2": 2}}
    for family, conditions in grouped.items():
        write(data_dir / f"{family}_reprobes.json", {"protocol": protocol, "conditions": conditions})
    finals = [r for r in results if r["checkpoint_step"] == 2012217344]
    report = {"protocol": protocol, "n_jobs": len(results),
              "coarse_rho_test_max_abs_difference": max(r.get("coarse_rho_test_max_abs_difference", 0) for r in results),
              "belief_error_max_abs_difference_from_saved": max(r.get("belief_error_abs_difference", 0) for r in results),
              "final_means": {}}
    coarse_rows = [r for r in results if "coarse_rho_test_mean_abs_difference" in r]
    if coarse_rows:
        report["coarse_rho_test_mean_abs_difference"] = float(np.average(
            [r["coarse_rho_test_mean_abs_difference"] for r in coarse_rows],
            weights=[r["coarse_rho_test_rows"] for r in coarse_rows]))
        report["coarse_rho_mean_covered_jobs"] = len(coarse_rows)
        report["coarse_rho_mean_test_rows"] = sum(r["coarse_rho_test_rows"] for r in coarse_rows)
        report["coarse_rho_differences_by_condition"] = {}
        for condition in sorted({r["condition"] for r in coarse_rows}):
            rows = [r for r in coarse_rows if r["condition"] == condition]
            report["coarse_rho_differences_by_condition"][condition] = {
                "maximum": max(r["coarse_rho_test_max_abs_difference"] for r in rows),
                "mean": float(np.average([r["coarse_rho_test_mean_abs_difference"] for r in rows],
                                         weights=[r["coarse_rho_test_rows"] for r in rows])),
                "n_jobs": len(rows), "n_test_rows": sum(r["coarse_rho_test_rows"] for r in rows)}
    comparisons = [r for r in results if "belief_error_abs_difference" in r]
    if comparisons:
        worst = max(comparisons, key=lambda r: r["belief_error_abs_difference"])
        report["saved_cpu_full_belief_comparison"] = {
            "n_checkpoints": len(comparisons),
            "median_absolute_difference": float(np.median([r["belief_error_abs_difference"] for r in comparisons])),
            "maximum": {key: worst[key] for key in ("condition", "seed", "checkpoint_step", "saved_belief_error", "belief_error_abs_difference")},
            "cpu_error_at_maximum": worst["scalars"]["belief"]["error"]}
    scratch = Path(jobs[0]["scratch"])
    report["timing"] = {name: read(scratch / f"{name}_timing.json")
                        for name in ("pilot_grouped_cv", "campaign_grouped_cv")
                        if (scratch / f"{name}_timing.json").exists()}
    if "pilot_grouped_cv" in report["timing"] and "campaign_grouped_cv" in report["timing"]:
        pilot, campaign = report["timing"]["pilot_grouped_cv"], report["timing"]["campaign_grouped_cv"]
        report["timing"]["pilot_start_to_campaign_end_seconds"] = (
            campaign["started_unix"] + campaign["elapsed_seconds"] - pilot["started_unix"])
    for family, conditions in grouped.items():
        archived = read(data_dir / f"{family}_trajectories.json")
        for condition in conditions:
            rows = [r for r in finals if r["condition"] == condition and r["family"] == family]
            saved = archived["conditions"][condition]["seeds"]
            report["final_means"][condition] = {
                "n_seeds": len(rows),
                "archived": {target: float(np.mean([run["errors"][target][-1] for run in saved.values()]))
                             for target in next(iter(saved.values()))["errors"]},
                "scalars": {target: float(np.mean([r["scalars"][target]["error"] for r in rows])) for target in rows[0]["scalars"]},
                "controls": {kind: {target: float(np.mean([r["controls"][kind][target]["error"] for r in rows]))
                                    for target in rows[0]["controls"][kind]} for kind in rows[0]["controls"]}}
    write(data_dir / "reprobe_summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--study", choices=PROFILES, default="eps02")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--stride", type=int, choices=(5, 10), default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    cpus = worker_cpus(args.workers)
    args.workers = len(cpus)
    data_dir = PROFILES[args.study]["data_dir"]
    jobs, selection = tasks(args.source.resolve(), args.scratch.resolve(), args.stride, data_dir)
    if args.aggregate_only:
        aggregate(jobs, selection, args.stride, data_dir)
        return
    if args.pilot:
        jobs = [next(t for t in jobs if t["family"] == family and t["condition"] == condition and t["step"] == step)
                for family, condition, step in (
                    ("ladder", "variant_1", 0), ("ladder", "variant_2", 0),
                    ("ladder", "variant_3", 0), ("reward_factors", "reward_both", 0),
                    ("ladder", "variant_1", 2012217344), ("ladder", "variant_2", 2012217344),
                    ("reward_factors", "reward_factor_1", 0), ("reward_factors", "reward_both", 2012217344))]
    started = time.time()
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    for cpu in cpus:
        queue.put(cpu)
    print(f"START {len(jobs)} jobs; {args.workers} single-CPU workers; seed {selection['representative_seed']}", flush=True)
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context, initializer=initialize, initargs=(queue,)) as pool:
        futures = [pool.submit(run_job, task) for task in jobs]
        for future in as_completed(futures):
            result = future.result()
            completed += 1
            if args.pilot or completed % 25 == 0 or completed == len(jobs):
                print(f"PROGRESS {completed}/{len(jobs)} elapsed={time.time()-started:.1f}s last={json.dumps(result)}", flush=True)
    elapsed = time.time() - started
    write(Path(args.scratch) / ("pilot_grouped_cv_timing.json" if args.pilot else "campaign_grouped_cv_timing.json"),
          {"jobs": len(jobs), "workers": args.workers, "started_unix": started, "elapsed_seconds": elapsed,
           "stride": args.stride})
    if not args.pilot:
        aggregate(jobs, selection, args.stride, data_dir)


if __name__ == "__main__":
    main()
