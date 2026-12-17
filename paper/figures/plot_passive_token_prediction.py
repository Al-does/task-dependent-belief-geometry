"""Plot the matched PPO-versus-CE passive token-prediction comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT.parent / "code"
OUTPUT_CURVE = ROOT / "figures" / "passive_token_prediction_belief_r2.pdf"
OUTPUT_SIMPLEX = ROOT / "figures" / "passive_token_prediction_belief_simplex.pdf"
OUTPUT_SUMMARY = ROOT / "experiments" / "Passive Token Prediction" / "figure_summary.json"
CUTOFF = 662_029
RUNS = {
    "ce": {
        "label": "Cross-entropy",
        "color": "#4C78A8",
        "marker": "o",
        "result": Path("experiments/mess3_token_guess_cycle_2/supervised_ce/results/mess3_token_guess_cycle_2-supervised_ce-seed45-2p5m-ppomatch"),
    },
    "ppo": {
        "label": "PPO",
        "color": "#F58518",
        "marker": "s",
        "result": Path("experiments/mess3_token_guess_cycle_2/ppo/results/mess3_token_guess_cycle_2-ppo-seed45-2p5m"),
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(source: Path) -> dict[str, dict[str, object]]:
    loaded = {}
    for key, spec in RUNS.items():
        result = source / spec["result"]
        curve_path = result / "checkpoint_probe_curve.json"
        manifest_path = result / "run_manifest.json"
        curve = json.loads(curve_path.read_text())
        checkpoints = [point for point in curve["checkpoints"] if point["agent_steps"] <= CUTOFF]
        if not checkpoints or checkpoints[-1]["agent_steps"] == 0:
            raise ValueError(f"no trained {key} checkpoint at or below {CUTOFF:,} tokens")
        selected = checkpoints[-1]
        image_path = result / "checkpoint_probes" / f"steps_{selected['agent_steps']:09d}" / "belief_simplex.png"
        loaded[key] = {
            "spec": spec,
            "result": result,
            "curve_path": curve_path,
            "manifest_path": manifest_path,
            "manifest": json.loads(manifest_path.read_text()),
            "checkpoints": checkpoints,
            "selected": selected,
            "image_path": image_path,
            "image": mpimg.imread(image_path),
        }
    return loaded


def _step_label(value: float, _: int) -> str:
    if value == 0:
        return "0"
    return f"{value / 1_000_000:g}M"


def _plot_curve(data: dict[str, dict[str, object]]) -> None:
    figure, axis = plt.subplots(figsize=(3.25, 2.45), constrained_layout=True)
    for key in ("ce", "ppo"):
        run = data[key]
        points = run["checkpoints"]
        steps = [point["agent_steps"] for point in points]
        errors = [1.0 - point["r_squared"] for point in points]
        spec = run["spec"]
        axis.plot(
            steps,
            errors,
            color=spec["color"],
            marker=spec["marker"],
            markersize=4,
            linewidth=1.25,
            label=spec["label"],
        )
    axis.set_xlim(-15_000, 700_000)
    axis.set_yscale("log")
    axis.xaxis.set_major_formatter(FuncFormatter(_step_label))
    axis.set_xlabel("Training tokens sampled (environment steps)")
    axis.set_ylabel(r"Held-out probe error $1-R^2$")
    axis.grid(alpha=0.22, which="major", linewidth=0.5)
    axis.grid(alpha=0.10, which="minor", axis="y", linewidth=0.4)
    axis.legend(frameon=False, loc="upper right")
    figure.savefig(OUTPUT_CURVE, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)


def _crop_panels(data: dict[str, dict[str, object]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ce_image = data["ce"]["image"]
    ppo_image = data["ppo"]["image"]
    if ce_image.shape != ppo_image.shape or ce_image.shape[:2] != (840, 1809):
        raise ValueError(f"unexpected source simplex image shapes: {ce_image.shape}, {ppo_image.shape}")
    target_ce = ce_image[110:800, 45:830]
    target_ppo = ppo_image[110:800, 45:830]
    if not np.array_equal(target_ce, target_ppo):
        raise ValueError("CE and PPO source plots do not contain the same target panel")
    ce_decoded = ce_image[110:800, 980:1765]
    ppo_decoded = ppo_image[110:800, 980:1765]
    return target_ce, ce_decoded, ppo_decoded


def _plot_simplex(data: dict[str, dict[str, object]]) -> None:
    panels = _crop_panels(data)
    ce = data["ce"]["selected"]
    ppo = data["ppo"]["selected"]
    titles = (
        "Bayesian Target",
        f"Cross Entropy\n$R^2 = {ce['r_squared']:.4f}$",
        f"PPO\n$R^2 = {ppo['r_squared']:.4f}$",
    )
    figure, axes = plt.subplots(1, 3, figsize=(4.15, 1.75), constrained_layout=True)
    for axis, panel, title in zip(axes, panels, titles):
        axis.imshow(panel, rasterized=True)
        axis.set_title(title, fontsize=7, pad=2)
        axis.axis("off")
    figure.savefig(OUTPUT_SIMPLEX, bbox_inches="tight", pad_inches=0.02, dpi=600)
    plt.close(figure)


def _write_summary(source: Path, data: dict[str, dict[str, object]]) -> None:
    point_counts = {data[key]["selected"]["probe"]["n_evaluated"] for key in ("ce", "ppo")}
    if len(point_counts) != 1:
        raise ValueError(f"CE and PPO simplex point counts differ: {point_counts}")
    summary = {
        "source_repository": source.name,
        "checkpoint_selection": {
            "rule": f"last measured checkpoint with agent_steps <= {CUTOFF}",
            "cutoff_tokens": CUTOFF,
            "token_accounting": "one newly revealed token per sampled environment step",
        },
        "curve": {},
        "simplex": {
            "n_points_per_panel": point_counts.pop(),
            "source_display_transform": "negative decoded coordinates clipped to zero, then each row renormalized",
            "matched_target_panel_verified_pixel_identical": True,
            "panels": ["Bayesian Target", "Cross Entropy", "PPO"],
        },
        "outputs": [str(OUTPUT_CURVE.relative_to(ROOT)), str(OUTPUT_SIMPLEX.relative_to(ROOT))],
    }
    for key in ("ce", "ppo"):
        run = data[key]
        selected = run["selected"]
        summary["curve"][key] = {
            "label": run["spec"]["label"],
            "run_id": run["manifest"]["run_id"],
            "experiment_commit": run["manifest"]["git"]["experiment_repository"]["commit"],
            "harness_commit": run["manifest"]["git"]["library"]["commit"],
            "curve_file": str(run["curve_path"].relative_to(source)),
            "curve_sha256": _sha256(run["curve_path"]),
            "selected_agent_steps": selected["agent_steps"],
            "selected_r_squared": selected["r_squared"],
            "selected_one_minus_r_squared": 1.0 - selected["r_squared"],
            "simplex_source_file": str(run["image_path"].relative_to(source)),
            "simplex_source_sha256": _sha256(run["image_path"]),
            "plotted_checkpoints": [
                {
                    "agent_steps": point["agent_steps"],
                    "r_squared": point["r_squared"],
                    "one_minus_r_squared": 1.0 - point["r_squared"],
                }
                for point in run["checkpoints"]
            ],
        }
    OUTPUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-repo", type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args()
    source = args.source_repo.resolve()
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
        }
    )
    data = _load(source)
    _plot_curve(data)
    _plot_simplex(data)
    _write_summary(source, data)
    print(f"wrote {OUTPUT_CURVE.relative_to(ROOT)}")
    print(f"wrote {OUTPUT_SIMPLEX.relative_to(ROOT)}")
    print(f"wrote {OUTPUT_SUMMARY.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
