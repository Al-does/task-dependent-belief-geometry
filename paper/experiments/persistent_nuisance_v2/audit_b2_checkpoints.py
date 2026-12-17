"""Check live B2 object sizes against all 75 run durability manifests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from harness.storage.b2 import B2StorageConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, default=Path(__file__).parent)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    config = B2StorageConfig.from_env()
    if config is None:
        raise RuntimeError("B2 credentials required")
    client = config.s3_client()
    runs = []
    for family in ("ladder", "reward_factors"):
        payload = json.loads((args.snapshots / f"{family}_trajectories.json").read_text())
        for condition, record in payload["conditions"].items():
            for seed, run in record["seeds"].items():
                runs.append((family, condition, seed, record["checkpoint_steps"], run))

    def audit(item):
        family, condition, seed, steps, run = item
        remote = json.loads((args.source / run["results_path"] / "run_manifest.json").read_text())["remote_artifacts"]
        manifest = json.loads(client.get_object(
            Bucket=remote["bucket"], Key=remote["canonical_manifest_key"])["Body"].read())
        files = {row["relative_path"]: row for row in manifest["files"]
                 if row["relative_path"].startswith("checkpoints/")}
        expected = {f"checkpoints/step_{step:010d}.npz" for step in steps}
        if set(files) != expected:
            raise ValueError(f"checkpoint manifest mismatch: {run['run_id']}")
        live = {}
        for page in client.get_paginator("list_objects_v2").paginate(
                Bucket=remote["bucket"], Prefix=remote["prefix"] + "/checkpoints/"):
            live.update({row["Key"]: row["Size"] for row in page.get("Contents", [])})
        if any(live.get(row["key"]) != row["size_bytes"] for row in files.values()):
            raise ValueError(f"missing or wrong-sized live checkpoint: {run['run_id']}")
        return {"family": family, "condition": condition, "seed": int(seed),
                "run_id": run["run_id"], "checkpoint_count": len(files),
                "checkpoint_sizes_bytes": sorted({row["size_bytes"] for row in files.values()})}

    with ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(audit, runs))
    output = args.snapshots / "b2_checkpoint_audit.json"
    output.write_text(json.dumps({
        "verification": "live object presence and size versus durability manifest; not a hash download audit",
        "runs": records}, indent=2) + "\n")
    print(f"B2 audit: {len(records)} runs × 102 checkpoints = {sum(r['checkpoint_count'] for r in records)} live objects; all sizes match manifests")


if __name__ == "__main__":
    main()
