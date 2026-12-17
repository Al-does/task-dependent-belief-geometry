"""Render manuscript PN2 figures from archived metrics and CPU re-probes."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image, ImageChops

from plot_persistent_nuisance_v2 import (
    BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, COLORS, DATA, FACTOR_COLORS, ROOT,
    _curve, _xaxis,
)

sys.path.insert(0, str(ROOT / "experiments" / "persistent_nuisance_v2"))
from studies import PROFILES

SIZES = {"ladder": (396, 319.2423941040039), "coarse": (396, 159.5946807861328),
         "reward": (396.16845703125, 156.97012329101562)}
NAMES = {"ladder": "belief_quotient_ladder_probe_geometry_combined_shorter",
         "coarse": "belief_quotient_coarse_filter_combined",
         "reward": "reward_relevance_probe_error_shorter"}
RC = {"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
      "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6, "pdf.fonttype": 42}


def load(name, data_dir=DATA):
    return json.loads((data_dir / name).read_text())


def plotted_error(original, replacement=None):
    # Eight flagged early outliers plot their fresh-sample rerun median; the rule, cause and caveats
    # are documented in experiments/persistent_nuisance_v2/rerun_degenerate.py.
    if replacement is None:
        return original
    if original <= 1 or replacement["original_error"] != original:
        raise ValueError("replacement does not match a flagged original score")
    value = replacement["error"]
    if not np.isfinite(value) or value < 0:
        raise ValueError("invalid replacement error")
    return value


def archived_values(record, target):
    return np.asarray([[plotted_error(value, run.get("replaced_degenerate_fit", {}).get(target, {}).get(str(step)))
                        for step, value in zip(record["checkpoint_steps"], run["errors"][target])]
                       for run in (record["seeds"][str(s)] for s in range(42, 57))])


def reprobe_values(record, target, control=None):
    seeds = sorted(record["seeds"], key=int)
    if list(map(int, seeds)) != list(range(42, 57)):
        raise ValueError("expected complete seeds 42–56")
    steps = [r["checkpoint_step"] for r in record["seeds"][seeds[0]]]
    if not steps or steps != sorted(set(steps)):
        raise ValueError("expected nonempty ordered unique checkpoints")
    values = []
    for seed in seeds:
        rows = record["seeds"][seed]
        if [r["checkpoint_step"] for r in rows] != steps:
            raise ValueError("mismatched checkpoint grids")
        values.append([r["controls"][control][target]["error"] if control else
                       plotted_error(r["scalars"][target]["error"],
                                     r.get("replaced_degenerate_fit", {}).get(target)) for r in rows])
    return np.asarray(steps), np.asarray(values)


def controls(axis, record, target, color, indices, phase=0):
    result = {}
    for i, kind in enumerate(("shuffle_control", "random_input_control")):
        steps, values = reprobe_values(record, target, kind)
        result[kind] = _curve(axis, steps, values, indices, color,
                             style={"linestyle": (phase+i, (4, 2) if i == 0 else (1, 2))})
        for artist in (axis.lines[-1], axis.collections[-1]):
            artist.set_clip_on(True)
            artist.set_clip_path(axis.patch)
            artist.set_clip_box(axis.bbox)
    return result


def inset_style(axis):
    _xaxis(axis)
    axis.set_xticks([0, 100_000_000, 2_000_000_000])
    axis.set_xlabel("")
    axis.set_ylim(.85, 1.25)
    axis.set_yticks([.9, 1., 1.2])
    axis.set_title("Controls (zoom)", fontsize=6, pad=1)
    axis.tick_params(labelsize=5, pad=1, length=2)
    axis.set_zorder(10)
    axis.patch.set_facecolor("white")
    axis.patch.set_alpha(1)


def legend(figure, items, y, columns, x=.53):
    figure.legend([Line2D([], [], **s) for _, s in items], [t for t, _ in items],
                  loc="upper center", bbox_to_anchor=(x, y), ncol=columns,
                  frameon=False, handlelength=2.5, columnspacing=1.3, fontsize=6.5)


# Belief-Quotient Ladder environment (manuscript Appendix C). Studies share the transitions and
# tilts; emissions are recorded per study and omitted from the schematic where unrecorded.
LADDER_TRANSITION = np.array([[.995505, .002495, .002], [.002495, .995505, .002], [.005, .005, .99]])
LADDER_EMISSIONS = {"eps02": np.array([[.1125, .0375, .85], [.0375, .1125, .85], [.01, .01, .98]])}
LADDER_TILTS = {"Trivial": ((1, 1, 1), (-1, -1, -1)), "Reward-State": ((1, 1, -1), (-1, -1, -1)),
                "Full-State": ((1, -1, -1), (-1, 1, -1))}


def _probability(value):
    return f"{value:.4f}".rstrip("0")[1:]


def best_actions(tilt_x, tilt_y):
    """Action maximizing the next-step probability of state 3 from each state."""
    return ["X" if x > 0 else "Y" if y > 0 else "N" for x, y in zip(tilt_x, tilt_y)]


def schematic(fig, emission=None):
    """Draw the shared Noop dynamics, emissions and per-condition tilt signs, in points."""
    width, height = .47*SIZES["ladder"][0], .53*SIZES["ladder"][1]
    axis = fig.add_axes([0, .47, .47, .53])
    axis.set_xlim(0, width)
    axis.set_ylim(0, height)
    axis.axis("off")
    radius, centers = 8, {0: np.array([70., 130.]), 1: np.array([70., 82.]), 2: np.array([146., 106.])}
    arrow = {"arrowstyle": "-|>", "mutation_scale": 5, "lw": .6, "color": "black", "shrinkA": radius, "shrinkB": radius}
    for state, center in centers.items():
        axis.add_patch(Circle(center, radius, facecolor=".85" if state == 2 else "white", edgecolor="black", lw=.7))
        axis.text(*center, str(state+1), ha="center", va="center", fontsize=8)
    # (source, destination, curvature, label offset from the chord midpoint)
    for i, j, rad, offset in [(0, 2, -.22, (4, 14)), (2, 0, -.06, (-9, -4)), (1, 2, -.06, (-9, 4)),
                              (2, 1, -.22, (4, -14))]:
        axis.add_patch(FancyArrowPatch(centers[i], centers[j], connectionstyle=f"arc3,rad={rad}", **arrow))
        axis.text(*((centers[i]+centers[j])/2+offset), _probability(LADDER_TRANSITION[i, j]),
                  ha="center", va="center", fontsize=6)
    axis.add_patch(FancyArrowPatch(centers[0], centers[1], **{**arrow, "arrowstyle": "<|-|>"}))
    axis.text(centers[0][0]-3, 106, _probability(round(LADDER_TRANSITION[0, 1], 4)), ha="right", va="center", fontsize=6)
    for state, angle, (dx, dy), align in [(0, 90, (0, 21), ("center", "bottom")), (1, 270, (0, -21), ("center", "top")),
                                          (2, 0, (21, 0), ("left", "center"))]:
        start, end = (centers[state]+radius*np.array([np.cos(a), np.sin(a)])
                      for a in np.deg2rad([angle+38, angle-38]))
        axis.add_patch(FancyArrowPatch(start, end, connectionstyle="arc3,rad=-1.9",
                                       **{**arrow, "shrinkA": 0, "shrinkB": 0}))
        axis.text(*(centers[state]+(dx, dy)), _probability(round(LADDER_TRANSITION[state, state], 4)),
                  ha=align[0], va=align[1], fontsize=6)
    for state, (x, y), align in [] if emission is None else [
            (0, (56, 130), ("right", "center")), (1, (56, 82), ("right", "center")), (2, (146, 93), ("center", "top"))]:
        axis.text(x, y, "\n".join(f"{token} {_probability(p)}" for token, p in zip("ABC", emission[state])),
                  ha=align[0], va=align[1], fontsize=6, linespacing=1.15)
    columns, top = (8, 84, 118, 156), 52
    for y, lw in [(top, .7), (top-10, .4), (top-37, .7)]:
        axis.plot([6, 178], [y, y], color="black", lw=lw)
    for x, text in zip(columns, ("In state 1 / 2 / 3", "Tilt X", "Tilt Y", "Best action")):
        axis.text(x, top-5, text, ha="left" if x == columns[0] else "center", va="center", fontsize=6)
    signs = {1: "+", -1: "\u2212"}
    for row, (name, (tilt_x, tilt_y)) in enumerate(LADDER_TILTS.items()):
        y = top-15.5-8*row
        cells = [name, *("  ".join(signs[d] for d in tilt) for tilt in (tilt_x, tilt_y)),
                 "  ".join(best_actions(tilt_x, tilt_y))]
        for x, text in zip(columns, cells):
            axis.text(x, y, text, ha="left" if x == columns[0] else "center", va="center", fontsize=6)


def ladder(fig, rng, data_dir=DATA):
    archived, probes = load("ladder_trajectories.json", data_dir), load("ladder_reprobes.json", data_dir)
    schematic(fig, next((LADDER_EMISSIONS.get(study) for study, profile in PROFILES.items()
                         if profile["data_dir"] == data_dir), None))
    axis = fig.add_axes([.565, .575, .42, .33])
    inset = axis.inset_axes([.08, .11, .38, .24])
    summary = {}
    for j, (condition, record) in enumerate(archived["conditions"].items()):
        indices = rng.integers(0, 15, size=(BOOTSTRAP_RESAMPLES, 15))
        color = COLORS[f"{condition}_ctx32_ent"]
        values = archived_values(record, "belief")
        summary[condition] = {"archived_belief": _curve(axis, record["checkpoint_steps"], values, indices, color),
                              "controls": controls(inset, probes["conditions"][condition], "belief", color, indices, j)}
        controls(axis, probes["conditions"][condition], "belief", color, indices, j)
        component = fig.add_axes([.10+.302*j, .1048951049, .275, .2237762238])
        for target, c, dash, marker in [("rho", "#E45756", "-", "o"), ("delta", "#4C78A8", "--", "s")]:
            steps, errors = reprobe_values(probes["conditions"][condition], target)
            summary[condition][target] = _curve(component, steps, errors, indices, c, style={"linestyle": dash})
            component.lines[-1].set_marker(marker)
            component.lines[-1].set_markersize(2)
        component.set_yscale("log")
        component.set_ylim(5e-4, 2)
        _xaxis(component)
        component.set_xticks([0, 100_000_000, 2_000_000_000])
        component.set_title(record["label"], fontweight="bold", fontsize=7)
        if j == 0:
            component.set_ylabel(r"$1-R^2$ probe error")
        else:
            component.tick_params(labelleft=False)
        if j != 1:
            component.set_xlabel("")
    _xaxis(axis)
    axis.set_yscale("log")
    axis.set_ylim(.008, 1.4)
    axis.set_ylabel(r"$1-R^2$ probe error")
    inset_style(inset)
    inset.set_yticks([.9, 1.2])
    legend(fig, [(r["label"].removesuffix(" Quotient"), {"color": COLORS[f"{c}_ctx32_ent"], "lw": 1.7})
                 for c, r in archived["conditions"].items()], .993006993, 3, x=.775)
    legend(fig, [("On-policy probes", {"color": ".25"}), ("Shuffle control", {"color": ".25", "ls": "--"}),
                 ("Random-input control", {"color": ".25", "ls": ":"})], .4755244755, 3)
    legend(fig, [(r"Reward-state target $\rho_t=b_t(3)$", {"color": "#E45756", "marker": "o", "ms": 2}),
                 (r"State-distinction target $\delta_t=b_t(1)-b_t(2)$", {"color": "#4C78A8", "ls": "--", "marker": "s", "ms": 2})], .4237762238, 2)
    for text, x, y in [("(a)", .003, .958041958), ("(b)", .47, .958041958), ("(c)", .003, .4265734266)]:
        fig.text(x, y, text, fontsize=10, fontweight="bold")
    return summary


def coarse(fig, rng, data_dir=DATA):
    source = Image.open(ROOT / "figures" / "belief_quotient_projection.png").convert("RGB")
    bounds = ImageChops.difference(source, Image.new("RGB", source.size, "white")).getbbox()
    if bounds is None:
        raise ValueError("empty quotient schematic")
    image = fig.add_axes([0, .015, .485, .90])
    image.imshow(source.crop(bounds))
    image.axis("off")
    axis = fig.add_axes([.64, .23, .34, .55])
    data = load("ladder_reprobes.json", data_dir)
    record = data["conditions"]["variant_2"]
    indices = rng.integers(0, 15, size=(BOOTSTRAP_RESAMPLES, 15))
    summary = {}
    comparator = "belief" if data_dir == PROFILES["eps02"]["data_dir"] else "rho"
    for target, color, dash in [("coarse_b", "#4C78A8", "-"), (comparator, "#E45756", "--")]:
        steps, errors = reprobe_values(record, target)
        summary[target] = _curve(axis, steps, errors, indices, color, style={"linestyle": dash})
        axis.lines[-1].set_marker("o" if target == "coarse_b" else "None")
        axis.lines[-1].set_markersize(2)
    maximum = max(r["coarse_rho_test_max_abs_difference"] for c in data["conditions"].values()
                  for rows in c["seeds"].values() for r in rows if "coarse_rho_test_max_abs_difference" in r)
    axis.set_yscale("log")
    _xaxis(axis)
    axis.set_xticks([0, 100_000_000, 2_000_000_000])
    axis.set_ylabel(r"$1-R^2$ probe error")
    axis.set_title("Reward-State Quotient", fontsize=7)
    axis.legend([Line2D([], [], color="#4C78A8", marker="o", ms=2),
                 Line2D([], [], color="#E45756", ls="--")],
                [r"Exact quotient $c_t[B]$", r"Full belief $b_t$" if comparator == "belief" else r"Full-filter $\rho$"],
                fontsize=6, loc="upper right", frameon=False)
    if maximum < 1e-6:
        fig.text(.81, .035, rf"max $|c[B]-\rho|={maximum:.1e}$", ha="center", fontsize=6)
    for text, x in [("(a)", .003), ("(b)", .515)]:
        fig.text(x, .94, text, fontsize=10)
    return {"curves": summary, "max_coarse_rho_difference_all_applicable_runs": maximum}


REWARD_SCHEMATIC = .31  # fraction of the Reward Relevance figure width given to the schematic
FACTOR_REWARDS = {"Joint Reward": ("+1", "+1"), "Marginal Reward": ("+1", "0")}


def factor_schematic(fig):
    """Draw the two independent factors, their agent loop and per-condition rewards, in points."""
    width, height = REWARD_SCHEMATIC*SIZES["reward"][0], SIZES["reward"][1]
    axis = fig.add_axes([0, 0, REWARD_SCHEMATIC, 1])
    axis.set_xlim(0, width)
    axis.set_ylim(0, height)
    axis.axis("off")
    radius, box = 6, {"boxstyle": "round,pad=0,rounding_size=4", "lw": .7}
    arrow = {"arrowstyle": "-|>", "mutation_scale": 5, "lw": .6, "color": "black", "shrinkA": 0, "shrinkB": 0}
    for (name, color), left in zip(FACTOR_COLORS.items(), (12, 68)):
        axis.add_patch(FancyBboxPatch((left, 88), 50, 44, facecolor=(*matplotlib.colors.to_rgb(color), .1),
                                      edgecolor=color, **box))
        axis.text(left+25, 136, name.replace("_", " ").capitalize(), color=color, fontweight="bold",
                  ha="center", va="bottom", fontsize=7)
        centers = {0: np.array([left+13., 121.]), 1: np.array([left+13., 99.]), 2: np.array([left+37., 110.])}
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            axis.add_patch(FancyArrowPatch(centers[i], centers[j], **{
                **arrow, "arrowstyle": "<|-|>", "mutation_scale": 4, "shrinkA": radius, "shrinkB": radius}))
        for state, center in centers.items():
            axis.add_patch(Circle(center, radius, facecolor=".85" if state == 2 else "white", edgecolor="black", lw=.7))
            axis.text(*center, str(state+1), ha="center", va="center", fontsize=6.5)
        axis.add_patch(FancyArrowPatch((left+19, 88), (left+19, 68), **arrow))
        axis.add_patch(FancyArrowPatch((left+31, 68), (left+31, 88), **arrow))
        axis.text(left+16.5, 82, "token", ha="right", va="center", fontsize=6)
        axis.text(left+33.5, 74, "action", ha="left", va="center", fontsize=6)
    axis.add_patch(FancyBboxPatch((12, 54), 106, 14, facecolor="white", edgecolor="black", **box))
    axis.text(65, 61, "Agent", ha="center", va="center", fontsize=7)
    columns, top = (6, 78, 108), 44
    for y, lw in [(top, .7), (top-10, .4), (top-29, .7)]:
        axis.plot([4, 121], [y, y], color="black", lw=lw)
    for x, text, color in zip(columns, ("Reward in state 3", "Factor 1", "Factor 2"), ("black", *FACTOR_COLORS.values())):
        axis.text(x, top-5, text, color=color, ha="left" if x == columns[0] else "center", va="center", fontsize=6)
    for row, (name, rewards) in enumerate(FACTOR_REWARDS.items()):
        for x, text in zip(columns, (name, *rewards)):
            axis.text(x, top-15.5-8*row, text, ha="left" if x == columns[0] else "center", va="center", fontsize=6)


def reward(fig, rng, data_dir=DATA):
    archived, probes = load("reward_factors_trajectories.json", data_dir), load("reward_factors_reprobes.json", data_dir)
    factor_schematic(fig)
    summary = {}
    for j, (condition, record) in enumerate(archived["conditions"].items()):
        axis = fig.add_axes([.40+.305*j, .28, .275, .60])
        inset = axis.inset_axes([.13, .11, .33, .19])
        indices = rng.integers(0, 15, size=(BOOTSTRAP_RESAMPLES, 15))
        summary[condition] = {}
        for i, (target, color) in enumerate(FACTOR_COLORS.items()):
            values = archived_values(record, target)
            summary[condition][target] = {
                "archived": _curve(axis, record["checkpoint_steps"], values, indices, color),
                "controls": controls(inset, probes["conditions"][condition], target, color, indices, 2*i)}
            controls(axis, probes["conditions"][condition], target, color, indices, 2*i)
        inset_style(inset)
        inset.set_yticks([.9, 1.2])
        _xaxis(axis)
        axis.set_yscale("log")
        axis.set_ylim(.02, 1.5)
        axis.set_title(record["label"], fontweight="bold", fontsize=7)
        if j == 0:
            axis.set_ylabel(r"$1-R^2$ probe error")
        else:
            axis.tick_params(labelleft=False)
        fig.text(.388+.305*j, .915, "(b)" if j == 0 else "(c)", fontsize=10, fontweight="bold")
    fig.text(.003, .915, "(a)", fontsize=10, fontweight="bold")
    legend(fig, [("Factor 1", {"color": FACTOR_COLORS["factor_1"]}), ("Factor 2", {"color": FACTOR_COLORS["factor_2"]}),
                 ("Shuffle", {"color": ".25", "ls": "--"}), ("Random input", {"color": ".25", "ls": ":"})], .10, 4, x=.685)
    return summary


def render(family, output=None, study="eps02"):
    plt.rcParams.update(RC)
    fig = plt.figure(figsize=tuple(v/72 for v in SIZES[family]))
    data_dir = PROFILES[study]["data_dir"]
    summary = {"source_commit": PROFILES[study]["source_commit"], "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
               "bootstrap_seed": BOOTSTRAP_SEED, "interval": "pointwise 95% complete-seed bootstrap",
               "data": {"ladder": ladder, "coarse": coarse, "reward": reward}[family](fig, np.random.default_rng(BOOTSTRAP_SEED), data_dir)}
    if (data_dir / "degenerate_fit_reruns.json").exists():
        summary["selective_fresh_sample_reruns"] = "degenerate_fit_reruns.json; original errors retained in input snapshots"
    output = Path(output) if output else ROOT / "figures" / f"{NAMES[family]}.pdf"
    fig.savefig(output, dpi=300, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    (data_dir / f"{family}_final_figure_summary.json").write_text(json.dumps(summary, separators=(",", ":"), allow_nan=False)+"\n")
    print(f"Wrote {output.name}: {SIZES[family]} pt; {output.stat().st_size} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=(*NAMES, "all"), default="all")
    parser.add_argument("--study", choices=PROFILES, default="eps02")
    args = parser.parse_args()
    for family in NAMES if args.figure == "all" else (args.figure,):
        render(family, study=args.study)


if __name__ == "__main__":
    main()
