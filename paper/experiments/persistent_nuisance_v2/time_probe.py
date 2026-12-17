"""Verify a durable JAX checkpoint and time the historical CPU probe protocol.

Run from the PR #231 experiment checkout using its Python environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ["JAX_PLATFORMS"] = "cpu"

import jax

from experiments.belief_quotient_history_jax_2026_11.continuation import load_params
from experiments.belief_quotient_history_jax_2026_11.env import make_process
from experiments.belief_quotient_history_jax_2026_11.models import ModelSpec
from experiments.belief_quotient_history_jax_2026_11.probe import probe_checkpoint
from experiments.belief_quotient_history_jax_2026_11.shared import belief_targets
from harness.storage.b2 import B2StorageConfig


def checkpoint_cache_path(cache: Path, run_id: str, relative_path: str) -> Path:
    return cache / run_id / Path(relative_path).name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    recipe = json.loads((args.run / "resolved_recipe.json").read_text())
    summary = json.loads((args.run / "condition_summary.json").read_text())
    manifest = json.loads((args.run / "run_manifest.json").read_text())
    remote = manifest["remote_artifacts"]
    storage = B2StorageConfig.from_env()
    if storage is None:
        raise RuntimeError("B2 credentials required")
    client = storage.s3_client()
    durability = json.loads(client.get_object(
        Bucket=remote["bucket"], Key=remote["canonical_manifest_key"])["Body"].read())
    files = {row["relative_path"]: row for row in durability["files"]}
    expected = {f"checkpoints/step_{row['checkpoint_step']:010d}.npz"
                for row in summary["checkpoint_reports"]}
    listed = {name for name in files if name.startswith("checkpoints/")}
    if expected != listed:
        raise ValueError("durability checkpoint list differs from checkpoint reports")
    live = {}
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=remote["bucket"], Prefix=remote["prefix"] + "/checkpoints/"):
        live.update({row["Key"]: row["Size"] for row in page.get("Contents", [])})
    if any(live.get(files[name]["key"]) != files[name]["size_bytes"] for name in expected):
        raise ValueError("missing or wrong-sized B2 checkpoint")
    final = summary["checkpoint_reports"][-1]
    row = files[f"checkpoints/step_{final['checkpoint_step']:010d}.npz"]
    path = checkpoint_cache_path(args.cache, manifest["run_id"], row["relative_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        client.download_file(remote["bucket"], row["key"], str(path))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != row["sha256"]:
        raise ValueError("downloaded checkpoint hash mismatch")
    print(f"Verified {len(expected)} checkpoint objects on B2; final {path.stat().st_size} bytes; SHA256 {digest}", flush=True)
    spec = ModelSpec(**recipe["model"])
    process = make_process(**recipe["process"])
    params = load_params(path, spec)
    key = jax.random.fold_in(jax.random.PRNGKey(recipe["seed"]), 2)
    started = time.perf_counter()
    with jax.default_matmul_precision("highest"):
        report = probe_checkpoint(
            spec, process, params, key, smoke=False,
            episode_length=recipe["training"]["episode_length"],
            representation=final["representation"], targets=belief_targets)
    elapsed = time.perf_counter() - started
    result = {
        "run_id": manifest["run_id"], "seed": recipe["seed"],
        "checkpoint_step": final["checkpoint_step"], "checkpoint_bytes": path.stat().st_size,
        "checkpoint_sha256": digest, "b2_checkpoints_verified_present": len(expected),
        "jax_version": jax.__version__, "devices": list(map(str, jax.devices())),
        "matmul_precision": "highest", "wall_seconds_including_probe_jit": elapsed,
        "saved_error": 1 - final["targets"]["belief"]["r_squared"],
        "reproduced_error": 1 - report["targets"]["belief"]["r_squared"],
        "report": report,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
