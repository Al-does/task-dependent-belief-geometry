"""Selective fresh-sample reruns preserve original probe measurements."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

from reprobe import read
from rerun_degenerate import AUDIT, FRESH_KEYS, METHOD, apply_reruns, candidates, rare_action_rows
from studies import PROFILES

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "figures"))
from plot_persistent_nuisance_v2_final import archived_values, ladder, plotted_error, plt, reprobe_values


class RerunTests(unittest.TestCase):
    def test_rare_action_window_excludes_reset_and_expires(self):
        obs = np.zeros((2, 8, 6))
        obs[:, :, 4] = 1
        obs[0, 0, 4], obs[0, 0, 3] = 0, 1
        obs[1, 2, 4], obs[1, 2, 5] = 0, 1
        original = obs.copy()
        actual = rare_action_rows(obs, 1, 3)
        self.assertFalse(actual[0].any())
        np.testing.assert_array_equal(actual[1], [0, 0, 1, 1, 1, 0, 0, 0])
        self.assertTrue(rare_action_rows(obs, 1, 99)[1, 2:].all())
        np.testing.assert_array_equal(obs, original)
        for bad, context in [(obs[0], 3), (obs, 0)]:
            with self.assertRaises(ValueError):
                rare_action_rows(bad, 1, context)

    def test_exact_eight_flagged_pairs_and_raw_values_retained(self):
        data = PROFILES["eps02"]["data_dir"]
        archives = {f: read(data / f"{f}_trajectories.json") for f in ("ladder", "reward_factors")}
        probes = {f: read(data / f"{f}_reprobes.json") for f in archives}
        report = read(data / AUDIT)
        selected = candidates(archives, probes)
        self.assertEqual(len(selected), 8)
        self.assertEqual(selected, [{k: row[k] for k in selected[0]} for row in report["replacements"]])
        before_a, before_p = deepcopy(archives), deepcopy(probes)
        after_a, after_p = apply_reruns(archives, probes, report["replacements"])
        self.assertEqual(archives, before_a)
        self.assertEqual(probes, before_p)
        self.assertEqual(after_a, archives)
        self.assertEqual(after_p, probes)
        for row in report["replacements"]:
            family, condition, seed, target = row["family"], row["condition"], str(row["seed"]), row["target"]
            self.assertEqual(len(row["fresh_errors"]), len(FRESH_KEYS))
            self.assertEqual(row["error"], float(np.median(row["fresh_errors"])))
            self.assertLess(row["error"], 1)
            self.assertTrue(np.isclose(row["reproduced_error"], row["cpu_error"], rtol=1e-3))
            for location in row["locations"]:
                if location == "archived":
                    record = archives[family]["conditions"][condition]
                    index = record["checkpoint_steps"].index(row["checkpoint_step"])
                    values = archived_values(record, target)
                    flag = record["seeds"][seed]["replaced_degenerate_fit"][target][str(row["checkpoint_step"])]
                else:
                    record = probes[family]["conditions"][condition]
                    steps, values = reprobe_values(record, target)
                    index = list(steps).index(row["checkpoint_step"])
                    flag = record["seeds"][seed][index]["replaced_degenerate_fit"][target]
                self.assertEqual(values[int(seed)-42, index], row["error"])
                self.assertEqual(flag["raw_archived_error"], row["archived_error"])
                self.assertEqual(flag["raw_cpu_error"], row["cpu_error"])
                self.assertEqual((flag["method"], flag["audit"]), (METHOD, AUDIT))
                self.assertGreater(flag["original_error"], 1)
        for key, value in (("cpu_error", report["replacements"][0]["cpu_error"] + 1), ("error", .5),
                           ("fresh_errors", report["replacements"][0]["fresh_errors"][:-1])):
            bad = deepcopy(report["replacements"])
            bad[0][key] = value
            with self.assertRaises(ValueError):
                apply_reruns(archives, probes, bad)

    def test_unflagged_errors_and_invalid_replacements(self):
        self.assertEqual(plotted_error(.3), .3)
        self.assertEqual(plotted_error(2., {"original_error": 2., "error": .2}), .2)
        for original, replacement in [(.3, {"original_error": .3, "error": .2}),
                                      (2., {"original_error": 3., "error": .2}),
                                      (2., {"original_error": 2., "error": float("nan")}),
                                      (2., {"original_error": 2., "error": -1.})]:
            with self.assertRaises(ValueError):
                plotted_error(original, replacement)
        self.assertEqual(candidates({}, {}), [])
        self.assertEqual(apply_reruns({}, {}, []), ({}, {}))

    def test_v2_candidates_exclude_unsupported_reward_factor_targets(self):
        archives = {
            "ladder": {"conditions": {"variant_3": {
                "checkpoint_steps": [59768832],
                "seeds": {"43": {"errors": {"belief": [2.]}}}}}},
            "reward_factors": {"conditions": {"reward_factor_1": {
                "checkpoint_steps": [59768832],
                "seeds": {"43": {"errors": {"factor_2": [2.]}}}}}},
        }
        probes = {"ladder": {"conditions": {"variant_3": {"seeds": {
            "43": [{"checkpoint_step": 59768832, "scalars": {}}]}}}}}
        before_a, before_p = deepcopy(archives), deepcopy(probes)
        selected = candidates(archives, probes)
        self.assertTrue(selected)
        self.assertEqual(selected, candidates({"ladder": archives["ladder"]},
                                              {"ladder": probes["ladder"]}))
        self.assertTrue(all(row["family"] == "ladder" for row in selected))
        self.assertTrue(all(row["target"] in ("belief", "rho", "delta", "coarse_b")
                            for row in selected))
        self.assertEqual(candidates({"reward_factors": archives["reward_factors"]}, {}), [])
        self.assertEqual(archives, before_a)
        self.assertEqual(probes, before_p)

    def test_ladder_inset_does_not_intersect_curve_paths(self):
        from matplotlib.path import Path as PlotPath
        fig = plt.figure(figsize=(5.5, 6.2))
        try:
            ladder(fig, np.random.default_rng(42), PROFILES["eps02"]["data_dir"])
            fig.canvas.draw()
            axis = fig.axes[0]
            inset, = axis.child_axes
            for line in axis.lines:
                path = PlotPath(line.get_transform().transform(line.get_xydata()))
                self.assertFalse(path.intersects_bbox(inset.bbox, filled=False))
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
