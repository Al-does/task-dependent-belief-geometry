"""PN2 curves using the original ladder/reward-figure styles and seed bootstrap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments" / "persistent_nuisance_eps02"
FACTOR_COLORS = {"factor_1": "#E45756", "factor_2": "#54A24B"}
BOOTSTRAP_RESAMPLES = 50_000
BOOTSTRAP_SEED = 20260921
COLORS = {
    "variant_1_ctx32_ent": "#4C78A8",
    "variant_2_ctx32_ent": "#E45756",
    "variant_3_ctx32_ent": "#54A24B",
}
SERIES = {
    "on_policy": {
        "label": "On-policy probes",
        "linestyle": "-",
        "marker": "o",
        "linewidth": 1.7,
        "alpha": 0.17,
    },
    "shuffle_control": {
        "label": "Shuffle control",
        "linestyle": (0.0, (7.0, 4.0)),
        "marker": "s",
        "linewidth": 1.0,
        "alpha": 0.045,
    },
    "random_input_control": {
        "label": "Random-input control",
        "linestyle": (0.0, (1.5, 2.5)),
        "marker": "^",
        "linewidth": 1.0,
        "alpha": 0.045,
    },
}


def _bootstrap_mean(
    values: np.ndarray,
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bootstrap_means = values[indices].mean(axis=1)
    return (
        values.mean(axis=0),
        np.percentile(bootstrap_means, 2.5, axis=0),
        np.percentile(bootstrap_means, 97.5, axis=0),
    )


def _steps(value: float, _: int) -> str:
    if value == 0:
        return "0"
    return f"{value / 1e9:g}B" if value >= 1e9 else f"{value / 1e6:g}M"


def _xaxis(axis) -> None:
    axis.set_xscale("symlog", linthresh=20_000_000, linscale=0.5)
    axis.set_xlim(0, 2_100_000_000)
    axis.set_xticks([0, 20_000_000, 100_000_000, 500_000_000, 2_000_000_000])
    axis.xaxis.set_major_formatter(FuncFormatter(_steps))
    axis.set_xlabel("Environment steps")
    axis.grid(alpha=0.2, which="both", linewidth=0.5)


def _curve(axis, steps, values, indices, color, *, style=None):
    if values.shape != (15, len(steps)) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("expected finite positive errors for 15 complete seed trajectories")
    mean, low, high = _bootstrap_mean(values, indices)
    axis.plot(steps, mean, color=color, linewidth=1.7,
              linestyle="-" if style is None else style["linestyle"])
    axis.fill_between(steps, low, high, color=color, alpha=0.17, linewidth=0)
    return {"mean": mean.tolist(), "ci_95_low": low.tolist(), "ci_95_high": high.tolist()}


def _controls(axis, controls, condition, target, color, indices, seed_ids):
    """Read the per-seed checkpoint rows in the re-probe snapshots."""
    record = controls["conditions"][condition]["seeds"]
    steps = np.asarray([row["checkpoint_step"] for row in record[seed_ids[0]]])
    if not len(steps):
        raise ValueError("expected nonempty control checkpoints")
    if any([row["checkpoint_step"] for row in record[seed]] != steps.tolist()
           for seed in seed_ids):
        raise ValueError("mismatched control checkpoint grids")
    for series in ("shuffle_control", "random_input_control"):
        values = np.asarray([[row["controls"][series][target]["error"] for row in record[seed]]
                             for seed in seed_ids])
        _curve(axis, steps, values, indices, color, style=SERIES[series])


def plot(payload: dict, family: str, output: Path, controls: dict | None = None) -> None:
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "pdf.fonttype": 42})
    ladder = family == "ladder"
    figure, axes = plt.subplots(1, 1 if ladder else 2,
                               figsize=(5.5, 2.65 if ladder else 2.35), squeeze=False,
                               sharey=not ladder)
    figure.subplots_adjust(left=0.12, right=0.98, bottom=0.23,
                           top=0.80 if ladder else 0.86, wspace=0.16)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    summaries = {}
    insets = {}
    for i, (condition, record) in enumerate(payload["conditions"].items()):
        axis = axes[0, 0 if ladder else i]
        seeds = record["seeds"]
        seed_ids = sorted(seeds, key=int)
        if list(map(int, seed_ids)) != list(range(42, 57)):
            raise ValueError("expected seeds 42–56")
        indices = rng.integers(0, 15, size=(BOOTSTRAP_RESAMPLES, 15))
        steps = np.asarray(record["checkpoint_steps"])
        targets = ("belief",) if ladder else ("factor_1", "factor_2")
        summary = {"checkpoint_steps": steps.tolist(), "seed_ids": seed_ids, "targets": {}}
        if controls and axis not in insets:
            insets[axis] = axis.inset_axes([0.5, 0.60, 0.46, 0.30])
        inset = insets.get(axis)
        for target in targets:
            color = COLORS[f"{condition}_ctx32_ent"] if ladder else FACTOR_COLORS[target]
            values = np.asarray([seeds[seed]["errors"][target] for seed in seed_ids])
            summary["targets"][target] = _curve(axis, steps, values, indices, color)
            if inset is not None:
                _controls(inset, controls, condition, target, color, indices, seed_ids)
        if not ladder:
            difference = np.asarray([np.asarray(seeds[s]["errors"]["factor_2"])
                                     - seeds[s]["errors"]["factor_1"] for s in seed_ids])
            mean, low, high = _bootstrap_mean(difference, indices)
            summary["paired_factor_2_minus_factor_1"] = {
                "mean": mean.tolist(), "ci_95_low": low.tolist(), "ci_95_high": high.tolist()}
            axis.set_title(record["label"])
        summaries[condition] = summary
        axis.set_yscale("log")
        _xaxis(axis)
        if inset is not None:
            _xaxis(inset)
            inset.set_xlabel("")
            inset.set_title("Controls", fontsize=6.5)
            inset.tick_params(labelsize=5.7)
    axes[0, 0].set_ylabel(r"$1-R^2$ probe error")
    if ladder:
        handles = [Line2D([0], [0], color=COLORS[f"{c}_ctx32_ent"], linewidth=1.7)
                   for c in payload["conditions"]]
        labels = [r["label"] for r in payload["conditions"].values()]
    else:
        handles = [Line2D([0], [0], color=color, linewidth=1.7)
                   for color in FACTOR_COLORS.values()]
        labels = ["Factor 1", "Factor 2"]
    figure.legend(handles, labels, loc="upper center" if ladder else "lower center",
                  bbox_to_anchor=(0.54, 0.98 if ladder else 0.0),
                  ncol=3 if ladder else 2, frameon=False)
    figure.savefig(output, bbox_inches="tight", pad_inches=0.02)
    figure.savefig(output.with_suffix(".png"), dpi=180, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    result = {"source": payload["source"], "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
              "bootstrap_seed": BOOTSTRAP_SEED, "interval": "pointwise 95% complete-seed bootstrap",
              "controls_included": controls is not None, "conditions": summaries}
    (DATA / f"{family}_figure_summary.json").write_text(
        json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"wrote {output} and {output.with_suffix('.png')}")


def main() -> None:
    from plot_persistent_nuisance_v2_final import main as render_final

    render_final()


if __name__ == "__main__":
    main()
