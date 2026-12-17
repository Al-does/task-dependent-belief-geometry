"""Render the RockSample belief-steering figure from held-out confirmation reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path("experiments/rocksample_jax_2026_10/results/belief_steering_r7_twin_20261112")
AGENTS = (0, 1, 2)
UPDATES = {29: "30M", 316: "330M"}
FIGURE_UPDATE = 29
PROTOCOL = dict(site="block1", rank=4, strength=1.25)
COORDINATES = ("(1,0)", "(2,1)", "(1,2)", "(2,2)", "(4,2)", "(0,3)", "(3,4)")


def reports(experiments: Path) -> dict[tuple[int, int], dict]:
    out = {}
    for update in UPDATES:
        for agent in AGENTS:
            report = json.loads((experiments / RESULTS / f"agent{agent}_update{update}.json").read_text())
            if (report["agent"], report["update"], report["protocol"]) != (agent, update, PROTOCOL):
                raise ValueError(f"Unexpected report: agent {agent}, update {update}")
            if (report["fit_seed"], report["eval_seed"], report["episodes"]) != (77003, 88019, 1024):
                raise ValueError("Unexpected confirmation protocol")
            out[update, agent] = report["cells"]
    return out


def cell(cells: dict, rock: int, direction: str, variant: str) -> dict:
    return cells[f"{rock}|{direction}|{variant}"]


VARIANT = "steer_rank128"  # full-rank twin steering (no SVD down-projection)


def selectivity(data: dict, direction: str) -> np.ndarray:
    """Rows: steered rock.  Columns: rock whose sampling rate is measured."""
    field = "picked_good_by_rock" if direction == "Good→Bad" else "picked_bad_by_rock"
    counts = np.zeros((2, len(COORDINATES), len(COORDINATES)))
    for agent in AGENTS:
        for rock in range(len(COORDINATES)):
            counts[:, rock] += np.asarray(cell(data[FIGURE_UPDATE, agent], rock, direction, VARIANT)[field])
    return counts[0] / counts[1]


def heatmap(ax, matrix: np.ndarray, title: str, *, ylabels: bool):
    image = ax.pcolormesh(matrix, cmap="viridis", vmin=0, vmax=1, edgecolors="white", linewidth=0.3)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ticks = np.arange(len(COORDINATES)) + 0.5
    ax.set_xticks(ticks, COORDINATES, rotation=90, fontsize=5.5)
    ax.set_yticks(ticks, COORDINATES if ylabels else [], fontsize=5.5)
    ax.tick_params(length=0, pad=1.5)
    ax.set_title(title, fontsize=7, pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def draw(fig, data: dict, *, width: float, height: float, side: float, low: float) -> None:
    box = side / height
    axes = [fig.add_axes(rect) for rect in (
        (0.115, low, side / width, box), (0.525, low, side / width, box))]
    heatmap(axes[0], selectivity(data, "Good→Bad"), "Good rocks", ylabels=True)
    image = heatmap(axes[1], selectivity(data, "Bad→Good"), "Bad rocks", ylabels=False)
    axes[0].set_ylabel("Steered rock", labelpad=2)
    fig.text(0.497, low - 0.16, "Rock whose sampling is measured", ha="center", va="top", fontsize=7)
    colorbar = fig.colorbar(image, cax=fig.add_axes((0.90, low, 0.013, box)))
    colorbar.set_label("Sampling rate", fontsize=7, labelpad=2)
    colorbar.ax.tick_params(labelsize=6, length=2)
    colorbar.outline.set_visible(False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-repo", type=Path, default=ROOT.parent / "code")
    parser.add_argument("--preview-dir", type=Path)
    args = parser.parse_args()
    if args.preview_dir is not None and not args.preview_dir.is_dir():
        parser.error("--preview-dir must be an existing directory")
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    data = reports(args.experiments_repo)
    fig = plt.figure(figsize=(5.5, 3.0))
    draw(fig, data, width=5.5, height=3.0, side=1.95, low=0.27)
    fig.savefig(ROOT / "figures/rocksample_belief_steering.pdf")
    if args.preview_dir is not None:
        fig.savefig(args.preview_dir / "rocksample_belief_steering.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
