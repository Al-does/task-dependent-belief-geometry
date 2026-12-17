"""Final-checkpoint merged-token probes and paired closed-loop A/B mixing."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "persistent_nuisance_v2"))
from reprobe import (
    coarse_filter, fit_score, flatten, initialize, read, runtime, worker_cpus, write,
)

import numpy as np

DATA = Path(__file__).parent
VERSION = "eps02-coarse-comparison-v1"


def merged_filter(observations, process):
    """Three-state posterior given executed actions and A/B-merged tokens."""
    obs = np.asarray(observations)
    emission = np.asarray(process["emission"], dtype=np.float64)
    transitions = np.asarray(process["transitions"], dtype=np.float64)
    if obs.ndim != 3 or not obs.shape[0] or not obs.shape[1] or obs.shape[2] != 6:
        raise ValueError("expected nonempty episode histories with three tokens and actions")
    emission = np.stack((emission[:, :2].sum(1), emission[:, 2]), axis=1)
    tokens = (obs[..., :3].argmax(-1) == 2).astype(int)
    actions = obs[..., 3:].argmax(-1)
    belief = np.broadcast_to(np.asarray(process["initial"], dtype=np.float64), (len(obs), 3)).copy()
    result = np.empty(obs.shape[:2] + (3,), dtype=np.float64)
    for t in range(obs.shape[1]):
        if t:
            belief = np.einsum("bi,bij->bj", belief, transitions[actions[:, t]])
        belief *= emission[:, tokens[:, t]].T
        belief /= belief.sum(1, keepdims=True)
        result[:, t] = belief
    return result


def mixed_process(process):
    emission = np.asarray(process["emission"], dtype=np.float64).copy()
    emission[:2, :2] = emission[:2, :2].sum(1, keepdims=True) / 2
    return {**process, "emission": emission.tolist()}


def run_job(task):
    from functools import partial
    from experiments.belief_quotient_history_jax_2026_11.continuation import load_params
    from experiments.belief_quotient_history_jax_2026_11.env import make_process
    from experiments.belief_quotient_history_jax_2026_11.models import ModelSpec
    from experiments.belief_quotient_history_jax_2026_11.reinforce import rollout

    source, scratch = Path(task["source"]), Path(task["scratch"])
    path = scratch / "checkpoints" / task["run_id"] / f"step_{task['step']:010d}.npz"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != task["checkpoint_sha256"]:
        raise ValueError("checkpoint hash differs from verified campaign")
    cache = scratch / "coarse_comparison_jobs" / task["run_id"] / f"{VERSION}.json"
    if cache.exists():
        result = read(cache)
        if result["checkpoint_sha256"] != digest or result["version"] != VERSION:
            raise ValueError("incompatible comparison cache")
        return result
    recipe = read(source / task["results_path"] / "resolved_recipe.json")
    jax, probe_rollout, _ = runtime()

    @partial(jax.jit, static_argnums=(0,))
    def reward_rollout(spec, process, params, key):
        return rollout(spec, process, params, key, 512, 1024, greedy=True)["reward"]

    with jax.default_matmul_precision("highest"):
        spec = ModelSpec(**recipe["model"])
        params = load_params(path, spec)
        process = make_process(**recipe["process"])
        length = recipe["training"]["episode_length"]
        keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(task["seed"]), 2))
        raw = [probe_rollout(spec, process, params, key, -(-n // (length-64)), length)
               for key, n in zip(keys, (60000, 80000))]
        features = [flatten(r["embedding"], 64, n) for r, n in zip(raw, (60000, 80000))]
        targets = [flatten(merged_filter(r["obs"], recipe["process"])[..., 2:3], 64, n)
                   for r, n in zip(raw, (60000, 80000))]
        merged_score, _ = fit_score(*features, *targets)
        beliefs = [flatten(r["belief"], 64, n) for r, n in zip(raw, (60000, 80000))]
        belief_score, _ = fit_score(*features, *beliefs)
        if not np.isclose(belief_score["error"], task["belief_error"], rtol=1e-8, atol=1e-10):
            raise ValueError("original full-belief score not reproduced")
        match = None
        if task["condition"] == "variant_2":
            match = max(float(np.abs(target - flatten(coarse_filter(r["obs"], recipe["process"])[..., None], 64, n)).max())
                        for target, r, n in zip(targets, raw, (60000, 80000)))
            assert match < 1e-12, "Reward-State merged filter must equal coarse_b"
            if not np.isclose(merged_score["error"], task["coarse_error"], rtol=1e-8, atol=1e-10):
                raise ValueError("original coarse score not reproduced")
        reward_key = jax.random.fold_in(jax.random.PRNGKey(task["seed"]), 3)
        original_reward = np.asarray(reward_rollout(spec, process, params, reward_key))
        mixed_reward = np.asarray(reward_rollout(spec, make_process(**mixed_process(recipe["process"])), params, reward_key))
        result = {"version": VERSION, "source_commit": "b3db18a1", "condition": task["condition"],
                  "seed": task["seed"], "run_id": task["run_id"], "checkpoint_step": task["step"],
                  "checkpoint_sha256": digest, "merged_token": merged_score, "belief": belief_score,
                  "merged_coarse_max_abs_difference": match,
                  "reward_original": float(original_reward.mean()), "reward_mixed": float(mixed_reward.mean()),
                  "reward_difference": float(mixed_reward.mean() - original_reward.mean())}
    write(cache, result)
    print(task["condition"], task["seed"], result["merged_token"]["error"],
          result["reward_original"], result["reward_mixed"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    archives, probes = read(DATA / "ladder_trajectories.json"), read(DATA / "ladder_reprobes.json")
    if archives["source"]["git_commit"] != "b3db18a1":
        raise ValueError("unexpected source revision")
    tasks = []
    for condition in ("variant_2", "variant_3"):
        record = archives["conditions"][condition]
        for seed in range(42, 57):
            run = record["seeds"][str(seed)]
            old = probes["conditions"][condition]["seeds"][str(seed)][-1]
            tasks.append({"source": str(args.source), "scratch": str(args.scratch), "condition": condition,
                          "seed": seed, "run_id": run["run_id"], "results_path": run["results_path"],
                          "step": old["checkpoint_step"], "checkpoint_sha256": old["checkpoint_sha256"],
                          "belief_error": old["scalars"]["belief"]["error"],
                          "coarse_error": old["scalars"].get("coarse_b", {}).get("error")})
    cpus = worker_cpus(args.workers)
    context = multiprocessing.get_context("spawn")
    with context.Manager() as manager:
        queue = manager.Queue()
        for cpu in cpus:
            queue.put(cpu)
        with ProcessPoolExecutor(len(cpus), mp_context=context, initializer=initialize, initargs=(queue,)) as pool:
            results = list(pool.map(run_job, tasks))
    summary = {}
    for condition in ("variant_2", "variant_3"):
        rows = [r for r in results if r["condition"] == condition]
        summary[condition] = {"merged_token_error": float(np.mean([r["merged_token"]["error"] for r in rows])),
                              "belief_error": float(np.mean([r["belief"]["error"] for r in rows])),
                              **{k: float(np.mean([r[k] for r in rows])) for k in
                                 ("reward_original", "reward_mixed", "reward_difference")}}
    write(DATA / "coarse_comparison.json", {"source_commit": "b3db18a1", "version": VERSION,
          "protocol": {"probe_rows": [60000, 80000], "probe_warmup": 64, "ridge": 1e-6,
                       "representation": "post_final_layer_norm/embedding", "matmul_precision": "highest",
                       "probe_key": "split(fold_in(PRNGKey(seed), 2))",
                       "reward_key": "fold_in(PRNGKey(seed), 3)", "reward_episodes": 512,
                       "reward_episode_length": 1024, "reward_warmup": 0, "policy": "greedy",
                       "reward_pairing": "same random key, independent closed-loop environments"},
          "summary": summary, "results": results})
    print(summary, flush=True)


if __name__ == "__main__":
    main()
