"""Render manuscript figures from the two dense-checkpoint RockSample runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path("experiments/rocksample_jax_2026_10/results/belief_probe_r7_20261002")
RUNS = ("20261002T182024Z-ad0c3a34", "20261002T191712Z-7f1dc1ef")
UPDATES = (0, 1, 2, 3, 4, 5, 6, 9, 14, 20, 29)
COLORS = ("#4C78A8", "#E45756", "#54A24B", "#B279A2")
COORDINATES = ("(1,0)", "(2,1)", "(1,2)", "(2,2)", "(4,2)", "(0,3)", "(3,4)")
# RockSample(5,7) layout (manuscript Appendix H): (x, y) with the origin at the southwest corner.
GRID, START, ROCKS = 5, (0, 2), ((1, 0), (2, 1), (1, 2), (2, 2), (4, 2), (0, 3), (3, 4))


def reports(experiments: Path) -> list[list[dict]]:
    directory = experiments / RESULTS
    manifest = json.loads((directory / "report/manifest.json").read_text())
    trajectories = []
    for run, run_id in enumerate(RUNS, start=1):
        for seed in range(4):
            trajectory = []
            for update in UPDATES:
                name = f"rep{run}_seed{seed}/update{update:03}.json"
                raw = (directory / name).read_bytes()
                if hashlib.sha256(raw).hexdigest() != manifest["inputs"][name]:
                    raise ValueError(f"Archive manifest mismatch: {name}")
                report = json.loads(raw)
                if (report["seed"], report["run_id"], report["update"], report["env_steps"]) != (
                    seed, run_id, update, update * 1_048_576,
                ):
                    raise ValueError(f"Unexpected run or checkpoint: {name}")
                if report["smoke"] or report["episodes_per_distribution"] != 512:
                    raise ValueError(f"Unexpected evaluation budget: {name}")
                policy = report["on_policy"]
                if policy["n_fit_episodes"] != 256 or policy["n_test_episodes"] != 256:
                    raise ValueError(f"Unexpected episode split: {name}")
                trajectory.append(report)
            if trajectory[-1]["independent_behavior"]["episodes"] != 4096:
                raise ValueError("Unexpected confirmation budget")
            trajectories.append(trajectory)
    for seed in range(4):
        first, second = trajectories[seed], trajectories[4 + seed]
        if first[0]["initialization_parameter_sha256"] != second[0]["initialization_parameter_sha256"]:
            raise ValueError("Matched-seed initializations differ")
        if first[1]["parameter_sha256"] == second[1]["parameter_sha256"]:
            raise ValueError("Expected first-update parameter divergence")
    return trajectories


def joint_metrics(policy: dict, stage: str = "final") -> dict:
    joint = policy["joint"]
    if "representations" not in joint:
        return joint[stage]["metrics"]
    if stage == "initialization":
        return joint["initialization"]["final"]["metrics"]
    return joint["representations"]["final"]["metrics"]


def save(fig: plt.Figure, name: str, preview: Path | None) -> None:
    fig.savefig(ROOT / "figures" / f"{name}.pdf", bbox_inches=None)
    if preview is not None:
        fig.savefig(preview / f"{name}.png", dpi=180, bbox_inches=None)
    plt.close(fig)


def draw_map(fig, left: float, bottom: float, height: float) -> float:
    """Draw the map with square cells in a subfigure; return the right edge in subfigure coordinates."""
    exit_width, edge = 0.8, GRID - 0.5
    width = height * (GRID + exit_width) / GRID * fig.bbox.height / fig.bbox.width
    ax = fig.add_axes((left, bottom, width, height))
    for line in np.arange(GRID + 1) - 0.5:
        ax.plot([-0.5, edge], [line, line], color="0.75", linewidth=0.5)
        ax.plot([line, line], [-0.5, edge], color="0.75", linewidth=0.5)
    ax.add_patch(Rectangle((edge, -0.5), exit_width, GRID, facecolor=COLORS[2], alpha=0.25, linewidth=0))
    ax.text(edge + exit_width / 2, START[1], "Exit (+10)", rotation=90, ha="center", va="center", fontsize=6.5)
    ax.plot(*zip(START, ROCKS[-1]), color="black", linewidth=0.8, linestyle=(0, (2, 2)))
    for rock in ROCKS:
        ax.add_patch(Circle(rock, 0.3, facecolor="0.6", edgecolor="0.25", linewidth=0.6, zorder=2))
        ax.text(*rock, "?", color="white", fontweight="bold", ha="center", va="center_baseline", fontsize=6, zorder=3)
    ax.plot(*START, marker=">", color="black", markersize=7, zorder=3)
    ax.set(xlim=(-0.5, edge + exit_width), ylim=(-0.5, edge), xticks=range(GRID), yticks=range(GRID))
    ax.tick_params(length=0, pad=2, labelsize=6.5)
    ax.spines[:].set_visible(False)
    fig.legend(handles=[
        Line2D([], [], color="black", marker=">", markersize=5, linestyle="none", label="Rover start"),
        Line2D([], [], color="0.6", marker="o", markeredgecolor="0.25", markeredgewidth=0.6, markersize=6,
               linestyle="none", label="Rock: +10 if Good, \u221210 if Bad"),
        Line2D([], [], color="black", linewidth=0.8, linestyle=(0, (2, 2)), label="Check: noisy reading of a rock"),
    ], loc="lower center", bbox_to_anchor=(left + width / 2, 0.005), ncol=1, frameon=False, handlelength=1.6)
    return left + width


def draw_reward_curves(fig, data: list[list[dict]], left: float = 0.12, legend_x: float = 0.5) -> None:
    ax = fig.add_axes((left, 0.34, 0.98 - left, 0.62))
    for run in range(2):
        for seed in range(4):
            trajectory = data[4 * run + seed]
            ax.plot(
                np.array([r["env_steps"] for r in trajectory]) / 1e6,
                [r["on_policy"]["behavior"]["return_mean"] for r in trajectory],
                color=COLORS[seed], linestyle="-" if run == 0 else "--",
                marker="o" if run == 0 else "s", markersize=2.5, linewidth=1.1,
            )
    ax.set(xlabel="Training steps (millions)", ylabel="Episode return",
           xlim=(-0.5, 31), ylim=(-5, 48), xticks=[0, 10, 20, 30])
    ax.grid(alpha=0.2)
    fig.legend(handles=[
        Line2D([], [], color=color, label=f"Seed {seed}")
        for seed, color in enumerate(COLORS)
    ], loc="lower center", bbox_to_anchor=(legend_x, 0.08), ncol=4, frameon=False)
    fig.legend(handles=[
        Line2D([], [], color="black", marker="o", markersize=3, label="Run 1"),
        Line2D([], [], color="black", marker="s", markersize=3, linestyle="--", label="Run 2"),
    ], loc="lower center", bbox_to_anchor=(legend_x, 0.005), ncol=2, frameon=False)


def reward_curves(data: list[list[dict]], preview: Path | None) -> None:
    fig = plt.figure(figsize=(5.5, 2.8))
    draw_reward_curves(fig, data)
    save(fig, "rocksample_reward", preview)


def learning(data: list[list[dict]], preview: Path | None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.6))
    fig.subplots_adjust(left=0.10, right=0.90, bottom=0.32, top=0.84, wspace=0.85)
    for ax, target in zip(axes, ("M", "J"), strict=True):
        reward = ax.twinx()
        for run in range(2):
            for seed in range(4):
                trajectory = data[4 * run + seed]
                steps = np.array([r["env_steps"] for r in trajectory]) / 1e6
                policies = [r["on_policy"] for r in trajectory]
                scores = [
                    p["marginals"]["final"]["metrics"] if target == "M" else joint_metrics(p)
                    for p in policies
                ]
                error = np.array([s["normalized_mse"] for s in scores])
                style = "-" if run == 0 else "--"
                ax.plot(steps, error, color=COLORS[seed], linestyle=style,
                        marker="o", markersize=2.5, linewidth=1.1)
                reward.plot(
                    steps, [p["behavior"]["return_mean"] for p in policies],
                    color=COLORS[seed], marker="^", markersize=2.5, linestyle=style, linewidth=0.9, alpha=0.55,
                )
                final_behavior = policies[-1]["behavior"]
                reward.errorbar(
                    steps[-1], final_behavior["return_mean"],
                    yerr=1.96 * final_behavior["return_sem"],
                    fmt="none", color=COLORS[seed], alpha=0.55,
                )
        ax.set(
            title=f"{'Marginal' if target == 'M' else 'Joint'} posterior",
            xlabel="Training steps (millions)", ylabel=r"Probe error $1-R^2$",
            xlim=(-1, 31.5), ylim=(0, 1.12), xticks=[0, 10, 20, 30],
        )
        reward.set(ylabel="Episode return", ylim=(-10, 50), yticks=[0, 20, 40])
        ax.grid(alpha=0.2)
    handles = [Line2D([], [], color=color, label=f"Seed {seed}") for seed, color in enumerate(COLORS)]
    fig.suptitle("Checkpoint trajectories", y=0.97, fontsize=9)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.105), ncol=4, frameon=False)
    fig.legend(handles=[
        Line2D([], [], color="black", label="Run 1"),
        Line2D([], [], color="black", linestyle="--", label="Run 2"),
    ], loc="lower center", bbox_to_anchor=(0.5, 0.055), ncol=2, frameon=False)
    fig.legend(handles=[
        Line2D([], [], color="black", marker="o", markersize=3, linestyle="none", label=r"Probe $1-R^2$"),
        Line2D([], [], color="black", marker="^", markersize=3, linestyle="none", alpha=0.55,
               label="Sampled-policy return"),
    ], loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=2, frameon=False)
    save(fig, "rocksample_learning", preview)


def heatmap(ax: plt.Axes, values: np.ndarray, title: str, *, maximum: float, minimum: float = 0) -> None:
    mesh = ax.pcolormesh(values, cmap="RdYlBu", vmin=minimum, vmax=maximum,
                        edgecolors="white", linewidth=0.7)
    ax.set_xticks(np.arange(7) + 0.5, COORDINATES, rotation=45, ha="right", fontsize=6.5)
    ax.set_yticks(np.arange(8) + 0.5, [f"Run {run} / seed {seed}" for run in (1, 2) for seed in range(4)])
    ax.invert_yaxis()
    ax.set(title=title, xlabel="Rock coordinate")
    for row, column in np.ndindex(values.shape):
        value = values[row, column]
        if np.isnan(value):
            label = "n/a"
        elif maximum == 1:
            label = f"{value:.2f}"
        else:
            label = "<0.1" if 0 < value < 0.05 else f"{value:.1f}"
        ax.text(column + 0.5, row + 0.5, label, ha="center", va="center", fontsize=6.5,
                color="white" if value > 0.8 * maximum or value < minimum + 0.1 * (maximum - minimum) else "black")
    bar = ax.figure.colorbar(mesh, ax=ax, orientation="horizontal", fraction=0.045, pad=0.28)
    bar.set_label(r"Held-out $R^2$" if maximum == 1 else "Episodes (%)")


def coordinates(data: list[list[dict]], preview: Path | None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.6))
    fig.subplots_adjust(left=0.19, right=0.96, bottom=0.16, top=0.87, wspace=0.12)
    values = np.array([
        [r["all"]["r_squared"] for r in trajectory[-1]["on_policy"]["marginals"]["final"]["per_rock"]]
        for trajectory in data
    ], dtype=float)
    sampled = 100 * np.array([
        trajectory[-1]["independent_behavior"]["sample_given_initial_good"] for trajectory in data
    ])
    heatmap(axes[0], values, r"(a)  Per-rock held-out $R^2$", maximum=1, minimum=-0.2)
    heatmap(axes[1], sampled, "(b)  Sampled, given\ninitially Good", maximum=100)
    axes[1].tick_params(axis="y", labelleft=False)
    save(fig, "rocksample_coordinates", preview)


def draw_diagnostic(fig, data: list[list[dict]]) -> None:
    axes = fig.subplots(1, 3)
    traces = axes[:2]
    reward = axes[2]
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.31, top=0.80, wspace=0.48)
    examples = [data[4 * run + 3][-1]["on_policy"]["example"] for run in range(2)]
    predictions = [np.asarray(example["predictions"])[:, 0] for example in examples]
    lower = min(-0.04, min(values.min() for values in predictions) - 0.04)
    upper = max(1.04, max(values.max() for values in predictions) + 0.04)
    for run, ax in enumerate(traces):
        example = examples[run]
        times = np.asarray(example["times"])
        target = np.asarray(example["targets"])[:, 0]
        decoded = predictions[run]
        checks = np.asarray(example["actions"]) == 5
        ax.plot(times, target, color="black", linewidth=1.2, drawstyle="steps-post")
        ax.plot(times, decoded, color=COLORS[3], linewidth=1.2)
        ax.plot(times[checks], np.full(checks.sum(), 0.02), "|", color="black", markersize=5,
                transform=ax.get_xaxis_transform())
        ax.set(title=f"Run {run + 1} / seed 3, rock (1,0)",
               xlabel="Episode time steps", xlim=(-1, 30), xticks=[0, 15, 30])
        ax.set_ylim(lower, upper)
        ax.set_yticks([0, 0.5, 1])
        ax.set_box_aspect(1)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    traces[0].set_ylabel("P(Rock is Good)")
    traces[1].tick_params(axis="y", labelleft=False)
    for run in range(2):
        trajectory = data[4 * run + 3]
        reward.plot(
            np.array([r["env_steps"] for r in trajectory]) / 1e6,
            [r["on_policy"]["behavior"]["return_mean"] for r in trajectory],
            color=COLORS[3], linestyle="-" if run == 0 else "--",
            marker="o" if run == 0 else "s", markersize=3, linewidth=1.2,
            label=f"Run {run + 1}",
        )
    reward.set(title="Seed 3 return", xlabel="Training steps (millions)",
               ylabel="Episode return", xlim=(-0.5, 31), ylim=(-5, 48), xticks=[0, 15, 30])
    reward.set_box_aspect(1)
    reward.legend(frameon=False, loc="lower right", fontsize=6.5)
    reward.grid(alpha=0.2)
    fig.legend(handles=[
        Line2D([], [], color="black", label="Bayesian target"),
        Line2D([], [], color=COLORS[3], label="Affine decoded belief"),
        Line2D([], [], color="black", marker="|", linestyle="none", label="Check this rock"),
    ], loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=3, frameon=False)


def diagnostic(data: list[list[dict]], preview: Path | None) -> None:
    fig = plt.figure(figsize=(5.5, 2.4))
    draw_diagnostic(fig, data)
    save(fig, "rocksample_diagnostic", preview)


def episodes(data: list[list[dict]], preview: Path | None) -> None:
    fig, axes = plt.subplots(8, 7, figsize=(5.5, 6.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.18, right=0.99, bottom=0.09, top=0.84, hspace=0.23, wspace=0.12)
    examples = [trajectory[-1]["on_policy"]["example"] for trajectory in data]
    predictions = [np.asarray(example["predictions"]) for example in examples]
    lower = min(-0.1, min(values.min() for values in predictions)) - 0.05
    upper = max(1.1, max(values.max() for values in predictions)) + 0.05
    for row, example in enumerate(examples):
        targets = np.asarray(example["targets"])
        for rock, ax in enumerate(axes[row]):
            ax.plot(example["times"], targets[:, rock], color="black", linewidth=0.7)
            ax.plot(example["times"], predictions[row][:, rock], color=COLORS[row % 4], linewidth=0.7)
            ax.set(ylim=(lower, upper), xticks=[0, 20], yticks=[0, 1])
            ax.tick_params(labelsize=6, pad=1, length=2)
            ax.grid(alpha=0.2)
            if row == 0:
                ax.set_title(COORDINATES[rock], fontsize=7)
        axes[row, 0].text(-0.8, 0.5, f"Run {row // 4 + 1}\nseed {row % 4}",
                          transform=axes[row, 0].transAxes, ha="right", va="center", fontsize=7)
    fig.suptitle("Representative Episode.", y=0.985, fontsize=9)
    fig.legend(handles=[
        Line2D([], [], color="black", label="Bayesian target"),
        Line2D([], [], color=COLORS[0], label="Affine decoded belief (seed color)"),
    ], loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=2, frameon=False)
    fig.supxlabel("Episode time steps", y=0.025, fontsize=8)
    fig.supylabel("P(Rock is Good)", x=0.015, fontsize=8)
    save(fig, "rocksample_episodes", preview)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-repo", type=Path, default=ROOT.parent / "code")
    parser.add_argument("--preview-dir", type=Path)
    args = parser.parse_args()
    if args.preview_dir is not None and not args.preview_dir.is_dir():
        parser.error("--preview-dir must be an existing directory")
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    data = reports(args.experiments_repo)
    reward_curves(data, args.preview_dir)
    learning(data, args.preview_dir)
    coordinates(data, args.preview_dir)
    diagnostic(data, args.preview_dir)
    episodes(data, args.preview_dir)


if __name__ == "__main__":
    main()
