"""Render the combined three-panel RockSample plateaus/steering figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_rocksample import draw_diagnostic, draw_map, draw_reward_curves, reports as behavior_reports  # noqa: E402
from plot_rocksample_belief_steering import draw as draw_steering, reports as steering_reports  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

WIDTH, HEIGHT = 5.5, 6.5
ROWS = (2.3, 1.9, 2.3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-repo", type=Path, default=ROOT.parent / "code")
    parser.add_argument("--preview-dir", type=Path)
    args = parser.parse_args()
    if args.preview_dir is not None and not args.preview_dir.is_dir():
        parser.error("--preview-dir must be an existing directory")
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    data = behavior_reports(args.experiments_repo)
    steering = steering_reports(args.experiments_repo)
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    top, middle, bottom = fig.subfigures(3, 1, height_ratios=ROWS, hspace=0)
    left = draw_map(top, 0.07, 0.34, 0.62) + 0.095
    draw_reward_curves(top, data, left=left, legend_x=(left + 0.98) / 2)
    draw_diagnostic(middle, data)
    draw_steering(bottom, steering, width=WIDTH, height=ROWS[2], side=1.5, low=0.28)
    top_edge = HEIGHT
    for letter, row in zip(("(a)", "(b)", "(c)"), ROWS):
        fig.text(0.005, (top_edge - 0.04) / HEIGHT, letter,
                 fontsize=10, fontweight="bold", va="top")
        top_edge -= row
    fig.savefig(ROOT / "figures/rocksample_plateaus_steering.pdf")
    if args.preview_dir is not None:
        fig.savefig(args.preview_dir / "rocksample_plateaus_steering.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
