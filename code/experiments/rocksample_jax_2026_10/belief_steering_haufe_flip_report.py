"""Generate compact JSON summaries and Markdown tables for Haufe flip-target steering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.rocksample_jax_2026_10 import belief_steering_cf as cf
from experiments.rocksample_jax_2026_10 import belief_steering_haufe_flip as hf

DIRECTIONS = ("Good→Bad", "Bad→Good")
CHECKPOINTS = {29: "30M", 316: "330M"}
HISTORICAL_DIR = (
    Path(__file__).resolve().parent / "results" / "belief_steering_r7_twin_20261112"
)


def fmt_ci(successes: int, n: int) -> str:
    lo, hi = cf.wilson(successes, n)
    return f"{successes / n:.3f} [{lo:.3f}, {hi:.3f}]"


def pool_confirm(reports: list[dict], name: str, site: int) -> dict:
    gb = [r["cells"][f"{rock}|Good→Bad|{name}"] for r in reports for rock in range(7)]
    bg = [r["cells"][f"{rock}|Bad→Good|{name}"] for r in reports for rock in range(7)]
    both = gb + bg

    gb_s = sum(round(c["target"] * c["episodes"]) for c in gb)
    gb_n = sum(c["episodes"] for c in gb)
    bg_s = sum(round(c["target"] * c["episodes"]) for c in bg)
    bg_n = sum(c["episodes"] for c in bg)
    og_s = sum(c["other_good_counts"][0] for c in both)
    og_n = sum(c["other_good_counts"][1] for c in both)
    ob_s = sum(c["other_bad_counts"][0] for c in both)
    ob_n = sum(c["other_bad_counts"][1] for c in both)

    return dict(
        name=name,
        site=site,
        site_name=hf.SITE_NAMES[site],
        target_gb=gb_s / gb_n,
        target_gb_ci95=cf.wilson(gb_s, gb_n),
        target_gb_counts=[gb_s, gb_n],
        target_bg=bg_s / bg_n,
        target_bg_ci95=cf.wilson(bg_s, bg_n),
        target_bg_counts=[bg_s, bg_n],
        other_good=og_s / og_n,
        other_good_ci95=cf.wilson(og_s, og_n),
        other_good_counts=[og_s, og_n],
        other_bad=ob_s / ob_n,
        other_bad_ci95=cf.wilson(ob_s, ob_n),
        other_bad_counts=[ob_s, ob_n],
        readout_target_gb=float(np.mean([c["readout_target"] for c in gb])),
        readout_target_bg=float(np.mean([c["readout_target"] for c in bg])),
        readout_other_good=float(np.mean([c["readout_other_good"] for c in both])),
        readout_other_bad=float(np.mean([c["readout_other_bad"] for c in both])),
        decoded_before_gb=float(np.mean([c["decoded_before"][site] for c in gb])),
        decoded_after_gb=float(np.mean([c["decoded_after"][site] for c in gb])),
        decoded_before_bg=float(np.mean([c["decoded_before"][site] for c in bg])),
        decoded_after_bg=float(np.mean([c["decoded_after"][site] for c in bg])),
        shift_norm_gb=float(np.mean([c["shift_norm"][site] for c in gb])),
        shift_norm_bg=float(np.mean([c["shift_norm"][site] for c in bg])),
        checks=float(np.mean([c["checks"] for c in both])),
        visit=float(np.mean([c["visit"] for c in both])),
        exit=float(np.mean([c["exit"] for c in both])),
        return_gb=float(np.mean([c["mean_return"] for c in gb])),
        return_bg=float(np.mean([c["mean_return"] for c in bg])),
    )


def cross_check_historical(reports: list[dict], update: int, hist_dir: Path) -> dict:
    """Compare reproduced baseline cells against 372b3f88's confirmation reports."""
    hist_reports = [
        json.loads((hist_dir / f"agent{a}_update{update}.json").read_text()) for a in range(3)
    ]
    mapping = {
        "intact": "intact",
        "steer_rank128": "steer_rank128",
        "steer": "steer",
        "steer_rank1": "steer_rank1",
        "control_steer": "control",
        "legacy_clamp": "legacy_clamp",
    }
    out = {}
    for new_name, old_name in mapping.items():
        cur = pool_confirm(reports, new_name, 0)
        ref = pool_confirm(hist_reports, old_name, 0)
        out[new_name] = dict(
            historical_name=old_name,
            target_gb_diff=round(cur["target_gb"] - ref["target_gb"], 6),
            target_bg_diff=round(cur["target_bg"] - ref["target_bg"], 6),
            other_good_diff=round(cur["other_good"] - ref["other_good"], 6),
            other_bad_diff=round(cur["other_bad"] - ref["other_bad"], 6),
            readout_gb_diff=round(cur["readout_target_gb"] - ref["readout_target_gb"], 6),
            readout_bg_diff=round(cur["readout_target_bg"] - ref["readout_target_bg"], 6),
            shift_norm_gb_diff=round(cur["shift_norm_gb"] - ref["shift_norm_gb"], 6),
            shift_norm_bg_diff=round(cur["shift_norm_bg"] - ref["shift_norm_bg"], 6),
        )
    return out


def ordered_rows(reports: list[dict], selection: dict, stage_label: str) -> list[tuple[str, str, int]]:
    """Return (display_label, cell_name, site) rows in structured comparison order."""
    meta = reports[0]["variant_meta"]
    rows = [
        ("`intact`", "intact", 0),
        ("`steer_rank128` (full-rank twin, block1, λ=1.25)", "steer_rank128", 0),
        ("`steer` (rank-4 twin, block1, λ=1.25)", "steer", 0),
        ("`steer_rank1` (rank-1 twin, block1, λ=1.25)", "steer_rank1", 0),
        ("`control_steer` (rand ctrl for rank-4 twin)", "control_steer", 0),
        ("`legacy_clamp` (0/1 target, nuis cal, block1, λ=1.0)", "legacy_clamp", 0),
        ("`control_legacy_clamp` (rand ctrl for legacy_clamp)", "control_legacy_clamp", 0),
    ]
    rules = tuple(selection.get("rules", ("site_clamp",)))
    stage_sel = selection[stage_label]["variants"]
    pooled_sel = selection["pooled_all6"]["variants"]
    for flip_rule in rules:
        for enc in hf.ENCODER_VARIANTS:
            vkey = hf.variant_key(enc, flip_rule, rules)
            entries = [
                ("best", int(stage_sel[vkey]["best_overall"]["site"]), float(stage_sel[vkey]["best_overall"]["strength"])),
                ("block1 best", 0, float(stage_sel[vkey]["best_block1"]["strength"])),
                ("block1 λ=1.0", 0, 1.0),
            ]
            p6 = pooled_sel[vkey]["best_overall"]
            p6_pair = (int(p6["site"]), float(p6["strength"]))
            if p6_pair not in {(s, l) for _, s, l in entries}:
                entries.append(("pooled-6 best", p6_pair[0], p6_pair[1]))
            seen = {}
            order = []
            for tag, s, l in entries:
                key = (s, l)
                if key not in seen:
                    seen[key] = [tag]
                    order.append(key)
                else:
                    seen[key].append(tag)
            for s, l in order:
                cname = hf.tune_variant_name(enc, s, l, rule=flip_rule)
                assert cname in meta, f"missing {cname}"
                tags = ", ".join(seen[(s, l)])
                rows.append((f"`{cname}` [{tags}]", cname, s))
                rows.append((f"`control_{cname}` [norm-matched ctrl]", f"control_{cname}", s))
    return rows


def render_main_table(reports: list[dict], rows: list[tuple[str, str, int]]) -> list[str]:
    lines = [
        "| Variant | Site | Target G→B | Target B→G | Other Good | Other Bad | "
        "Final RO G→B | Final RO B→G | RO Other G | RO Other B | "
        "Site bef→aft G→B | Site bef→aft B→G | Shift norm G→B | Shift norm B→G | "
        "Checks | Visited | Exited | Return G→B | Return B→G |",
        "|" + " --- |" * 19,
    ]
    for label, cname, site in rows:
        p = pool_confirm(reports, cname, site)
        lines.append(
            f"| {label} | {p['site_name']} | "
            f"{fmt_ci(*p['target_gb_counts'])} | {fmt_ci(*p['target_bg_counts'])} | "
            f"{fmt_ci(*p['other_good_counts'])} | {fmt_ci(*p['other_bad_counts'])} | "
            f"{p['readout_target_gb']:.2f} | {p['readout_target_bg']:.2f} | "
            f"{p['readout_other_good']:.2f} | {p['readout_other_bad']:.2f} | "
            f"{p['decoded_before_gb']:.2f}→{p['decoded_after_gb']:.2f} | "
            f"{p['decoded_before_bg']:.2f}→{p['decoded_after_bg']:.2f} | "
            f"{p['shift_norm_gb']:.2f} | {p['shift_norm_bg']:.2f} | "
            f"{p['checks']:.2f} | {p['visit']:.3f} | {p['exit']:.3f} | "
            f"{p['return_gb']:.1f} | {p['return_bg']:.1f} |"
        )
    return lines


def render_tuning_table(selection: dict, stage_label: str) -> list[str]:
    stage = selection[stage_label]
    lines = [
        f"### {stage_label} tuning grid (fit seed 41101, eval seed 61307, 512 ep; "
        f"intact: G→B={stage['intact']['gb']:.3f}, B→G={stage['intact']['bg']:.3f}, "
        f"Other Good={stage['intact']['other_good']:.3f}, Other Bad={stage['intact']['other_bad']:.3f})",
        "",
        "| Encoder | Site | λ | Score | Target G→B | Target B→G | Other Good | Other Bad | "
        "Final RO G→B | Final RO B→G | Shift norm G→B | Shift norm B→G | Checks | Exited |",
        "|" + " --- |" * 14,
    ]
    rules = tuple(selection.get("rules", ("site_clamp",)))
    for flip_rule in rules:
        for enc in hf.ENCODER_VARIANTS:
            vkey = hf.variant_key(enc, flip_rule, rules)
            info = stage["variants"][vkey]
            ov_name = info["best_overall"]["name"]
            b1_name = info["best_block1"]["name"]
            for row in info["grid"]:
                marks = []
                if row["name"] == ov_name:
                    marks.append("BEST")
                if row["name"] == b1_name:
                    marks.append("B1-BEST")
                mark = f" **[{','.join(marks)}]**" if marks else ""
                lines.append(
                    f"| `{vkey}`{mark} | {row['site_name']} | {row['strength']:g} | {row['score']:.4f} | "
                    f"{row['gb']:.3f} | {row['bg']:.3f} | {row['other_good']:.3f} | {row['other_bad']:.3f} | "
                    f"{row['readout_gb']:.2f} | {row['readout_bg']:.2f} | "
                    f"{row['shift_norm_gb']:.2f} | {row['shift_norm_bg']:.2f} | "
                    f"{row['checks']:.2f} | {row['exit']:.3f} |"
                )
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--historical-dir", type=Path, default=HISTORICAL_DIR)
    args = parser.parse_args()

    selection = json.loads((args.directory / "selection_summary.json").read_text())
    rules = tuple(selection.get("rules", ("site_clamp",)))
    summary = dict(
        rules=list(rules),
        fit_seed=hf.CONFIRM_FIT_SEED,
        eval_seed=hf.CONFIRM_EVAL_SEED,
        selection_rule=selection["30M"]["rule"],
        stages={},
        cross_check_372b3f88={},
    )

    if rules == ("site_clamp",):
        rule_desc = (
            "Flip-target Haufe steering uses `delta = lambda * (1 - 2 * D_i(h)) * e_i`, which "
            "targets `1 - D_i(h)` (zero push at prior 0.5) with the exact same direction-agnostic "
            "map for Good→Bad and Bad→Good."
        )
    else:
        rule_desc = (
            "Sensor-derived flip-target Haufe steering tracks the exact Bayesian marginal `m_i` "
            "from actual observations/actions (direction-agnostic, no rock-quality oracle): "
            "`bayes_add` uses `delta = lambda * (1 - 2 * m_i) * e_i` (zero push at `m_i = 0.5`), "
            "and `bayes_clamp` uses `delta = lambda * ((1 - m_i) - D_i(h)) * e_i`."
        )

    lines = [
        "# Apples-to-apples forward-model (Haufe) flip-target belief steering tables",
        "",
        "Generated by `belief_steering_haufe_flip_report.py`. Rates are pooled over seven target",
        "rocks and three upper-plateau agents (21,504 episodes per direction in confirmation;",
        f"10,752 per direction in tuning) with Wilson 95% intervals. {rule_desc}",
        "Every confirmed Haufe variant is paired with a probe-orthogonal random-direction control",
        "norm-matched to that variant at every decision step.",
        "",
    ]

    for update, label in CHECKPOINTS.items():
        reports = [
            json.loads((args.directory / f"confirm_agent{a}_update{update}.json").read_text())
            for a in range(3)
        ]
        rows = ordered_rows(reports, selection, label)
        summary["stages"][label] = {
            "checkpoints": [
                dict(
                    agent=r["agent"],
                    run=r["run"],
                    continuation_run=r["continuation_run"],
                    seed_index=r["seed_index"],
                    checkpoint_sha256=r["checkpoint_sha256"],
                    checkpoint_steps=r["checkpoint_steps"],
                )
                for r in reports
            ],
            "pooled": {cname: pool_confirm(reports, cname, site) for _, cname, site in rows},
            "per_agent": {
                str(a): {cname: pool_confirm([reports[a]], cname, site) for _, cname, site in rows}
                for a in range(3)
            },
            "encoder_diagnostics_mean": {
                enc: [
                    dict(
                        site=hf.SITE_NAMES[s],
                        mean_row_norm=float(
                            np.mean([r["fit"]["encoder_diagnostics"][enc][s]["row_norms"] for r in reports])
                        ),
                        mean_ew_diag=float(
                            np.mean([r["fit"]["encoder_diagnostics"][enc][s]["ew_diag"] for r in reports])
                        ),
                        max_ew_offdiag=float(
                            np.max([r["fit"]["encoder_diagnostics"][enc][s]["ew_offdiag_max"] for r in reports])
                        ),
                        mean_r2=float(np.mean([r["fit"]["r2"]["prob"][s] for r in reports])),
                    )
                    for s in range(cf.SITES)
                ]
                for enc in hf.ENCODER_VARIANTS
            },
        }
        if args.historical_dir.exists():
            summary["cross_check_372b3f88"][label] = cross_check_historical(
                reports, update, args.historical_dir
            )

        lines += [f"## {label} held-out confirmation (three agents pooled, fit 77003 / eval 88019, 1,024 ep)", ""]
        lines += render_main_table(reports, rows)
        lines.append("")

        lines += [f"### {label} encoder geometry diagnostics (fit seed 77003, mean across 3 agents × 7 rocks)", ""]
        lines += [
            "| Encoder | Site | Probe R² | Mean ‖e_i‖ | Mean (E W)_ii | Max |(E W)_ij| (i≠j) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for enc in hf.ENCODER_VARIANTS:
            for d in summary["stages"][label]["encoder_diagnostics_mean"][enc]:
                lines.append(
                    f"| `{enc}` | {d['site']} | {d['mean_r2']:.3f} | {d['mean_row_norm']:.2f} | "
                    f"{d['mean_ew_diag']:.3f} | {d['max_ew_offdiag']:.3f} |"
                )
        lines.append("")

        key_rows = [
            r
            for r in rows
            if r[1] in ("intact", "steer_rank128", "steer", "steer_rank1", "legacy_clamp")
            or ("[best" in r[0] and not r[1].startswith("control_"))
        ]
        for a in range(3):
            lines += [f"### {label} held-out confirmation — agent {a}", ""]
            lines += render_main_table([reports[a]], key_rows)
            lines.append("")

    if summary["cross_check_372b3f88"]:
        lines += ["## Cross-check against `372b3f88` historical confirmation reports", ""]
        lines += [
            "| Stage | Condition | Δ Target G→B | Δ Target B→G | Δ Other Good | Δ Other Bad | "
            "Δ RO G→B | Δ RO B→G | Δ Shift G→B | Δ Shift B→G |",
            "|" + " --- |" * 10,
        ]
        for label in ("30M", "330M"):
            for name, diffs in summary["cross_check_372b3f88"][label].items():
                lines.append(
                    f"| {label} | `{name}` | {diffs['target_gb_diff']:+.4f} | "
                    f"{diffs['target_bg_diff']:+.4f} | {diffs['other_good_diff']:+.4f} | "
                    f"{diffs['other_bad_diff']:+.4f} | {diffs['readout_gb_diff']:+.4f} | "
                    f"{diffs['readout_bg_diff']:+.4f} | {diffs['shift_norm_gb_diff']:+.3f} | "
                    f"{diffs['shift_norm_bg_diff']:+.3f} |"
                )
        lines.append("")

    lines += ["## Selection split full tuning grids", ""]
    for label in ("30M", "330M"):
        lines += render_tuning_table(selection, label)
        lines.append("")

    (args.directory / "confirmation_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    (args.directory / "tables.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {args.directory / 'confirmation_summary.json'} and {args.directory / 'tables.md'}")


if __name__ == "__main__":
    main()
