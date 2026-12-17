"""Contracts for archived/re-probed figure data and figure layout."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np
from matplotlib.path import Path as Outline

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "figures"))
from plot_persistent_nuisance_v2_final import (
    RC, SIZES, controls, inset_style, load, plt, reprobe_values, reward,
)


class FinalFigureTests(unittest.TestCase):
    def test_reprobe_grid_and_targets(self):
        for family in ("ladder", "reward_factors"):
            data = load(f"{family}_reprobes.json")
            for record in data["conditions"].values():
                target = "belief" if family == "ladder" else "factor_1"
                steps, values = reprobe_values(record, target, "shuffle_control")
                self.assertEqual(values.shape, (15, 26))
                np.testing.assert_array_equal(steps[:5], np.arange(5)*19922944)
                self.assertEqual(steps[0], 0)
                self.assertEqual(steps[-1], 2012217344)

    def test_missing_seed_and_mismatched_grid(self):
        record = load("ladder_reprobes.json")["conditions"]["variant_1"]
        incomplete = deepcopy(record)
        del incomplete["seeds"]["42"]
        with self.assertRaises(ValueError):
            reprobe_values(incomplete, "rho")
        record["seeds"]["43"].pop()
        with self.assertRaises(ValueError):
            reprobe_values(record, "rho")

    def test_archived_main_errors_retained(self):
        data = load("ladder_trajectories.json")
        values = data["conditions"]["variant_3"]["seeds"]["51"]["errors"]["belief"]
        self.assertEqual(len(values), 102)
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(data["source"]["git_commit"], "b3db18a1")

    def test_control_lines_and_bands_are_clipped(self):
        record = {"seeds": {str(seed): [
            {"checkpoint_step": step, "controls": {kind: {"belief": {"error": error}}
             for kind in ("shuffle_control", "random_input_control")}}
            for step, error in [(0, 100.), (19922944, 1.)]]
            for seed in range(42, 57)}}
        fig, axis = plt.subplots()
        try:
            indices = np.random.default_rng(42).integers(0, 15, size=(20, 15))
            controls(axis, record, "belief", "black", indices)
            inset_style(axis)
            fig.canvas.draw()
            for artist in [*axis.lines, *axis.collections]:
                self.assertTrue(artist.get_clip_on())
                np.testing.assert_allclose(artist.get_clip_box().bounds, axis.bbox.bounds)
            self.assertEqual(axis.patch.get_alpha(), 1)
        finally:
            plt.close(fig)

    def test_reward_schematic_and_insets_clear_plots_and_curves(self):
        with plt.rc_context(RC):
            fig = plt.figure(figsize=tuple(value/72 for value in SIZES["reward"]))
        try:
            with plt.rc_context(RC):
                reward(fig, np.random.default_rng(42))
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            schematic, *plots = fig.axes
            self.assertFalse(schematic.axison)
            self.assertEqual(len(plots), 2)
            for axis in plots:
                self.assertGreater(axis.get_tightbbox(renderer).x0, schematic.bbox.x1)
                self.assertEqual(axis.get_ylim(), (.02, 1.5))
                inset, = axis.child_axes
                box = inset.get_tightbbox(renderer)
                self.assertTrue(axis.bbox.contains(box.x0, box.y0) and axis.bbox.contains(box.x1, box.y1))
                curves = [line for line in axis.lines if line.get_linestyle() == "-"]
                self.assertEqual(len(curves), 2)
                for line in curves:
                    drawn = Outline(line.get_transform().transform(line.get_xydata())).interpolated(20)
                    self.assertFalse(any(box.contains(x, y) for x, y in drawn.vertices))
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
