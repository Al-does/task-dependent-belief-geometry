"""Merged-token targets and closed-loop emission mixing contracts."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "persistent_nuisance_eps02"))
from compare_coarse import merged_filter, mixed_process
from reprobe import coarse_filter, read
from studies import PROFILES


class CoarseComparisonTests(unittest.TestCase):
    def setUp(self):
        self.process = {"initial": [1/3]*3,
                        "emission": [[.1125, .0375, .85], [.0375, .1125, .85], [.01, .01, .98]],
                        "transitions": [[[.8, .1, .1], [.1, .8, .1], [.2, .2, .6]]]*3}
        self.obs = np.zeros((2, 100, 6))
        for i in range(2):
            for t in range(100):
                self.obs[i, t, (t+i) % 3] = 1
                if t:
                    self.obs[i, t, 3+t % 3] = 1

    def test_lumpable_merged_filter_equals_coarse_before_and_after_warmup(self):
        result = merged_filter(self.obs, self.process)
        np.testing.assert_allclose(result.sum(-1), 1, atol=1e-14)
        np.testing.assert_allclose(result[..., 2], coarse_filter(self.obs, self.process), atol=1e-14)
        np.testing.assert_allclose(result[:, 64:, 2], coarse_filter(self.obs, self.process)[:, 64:], atol=1e-14)
        swapped = self.obs.copy()
        swapped[..., [0, 1]] = swapped[..., [1, 0]]
        np.testing.assert_array_equal(merged_filter(swapped, self.process), result)

    def test_nonlumpable_filter_matches_episodewise_reference(self):
        self.process["transitions"] = deepcopy(self.process["transitions"])
        self.process["transitions"][1][1] = [.1, .7, .2]
        actual = merged_filter(self.obs, self.process)
        em = np.array(self.process["emission"])
        tr = np.array(self.process["transitions"])
        for i, episode in enumerate(self.obs):
            b = np.array(self.process["initial"])
            for t, obs in enumerate(episode):
                if t:
                    b = b @ tr[obs[3:].argmax()]
                b *= em[:, 2] if obs[2] else em[:, :2].sum(1)
                b /= b.sum()
                np.testing.assert_allclose(actual[i, t], b, atol=1e-14)
        with self.assertRaisesRegex(ValueError, "not strongly lumpable"):
            coarse_filter(self.obs, self.process)

    def test_mixing_preserves_process_and_c_emissions(self):
        before = deepcopy(self.process)
        mixed = mixed_process(self.process)
        self.assertEqual(self.process, before)
        self.assertEqual(mixed["transitions"], before["transitions"])
        em = np.array(mixed["emission"])
        np.testing.assert_array_equal(em[:, 2], np.array(before["emission"])[:, 2])
        np.testing.assert_allclose(em[:, 0], em[:, 1])
        np.testing.assert_allclose(em.sum(1), 1)

    def test_invalid_empty_histories(self):
        for shape in ((0, 100, 6), (2, 0, 6), (2, 100, 5), (100, 6)):
            with self.assertRaisesRegex(ValueError, "nonempty episode histories"):
                merged_filter(np.empty(shape), self.process)

    def test_committed_comparison_coverage_and_filter_assertions(self):
        report = read(PROFILES["eps02"]["data_dir"] / "coarse_comparison.json")
        rows = report["results"]
        self.assertEqual(len(rows), 30)
        for condition in ("variant_2", "variant_3"):
            selected = [r for r in rows if r["condition"] == condition]
            self.assertEqual([r["seed"] for r in selected], list(range(42, 57)))
            self.assertTrue(all(r["checkpoint_step"] == 2012217344 for r in selected))
            for key in ("reward_original", "reward_mixed"):
                self.assertTrue(all(0 <= r[key] <= 1 for r in selected))
            if condition == "variant_2":
                self.assertTrue(all(r["merged_coarse_max_abs_difference"] < 1e-12 for r in selected))
            for r in selected:
                self.assertAlmostEqual(r["reward_mixed"] - r["reward_original"], r["reward_difference"])

    def test_eps02_coarse_panel_compares_full_belief_not_rho(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "figures"))
        from plot_persistent_nuisance_v2_final import coarse, plt, reprobe_values
        data = PROFILES["eps02"]["data_dir"]
        fig = plt.figure()
        try:
            summary = coarse(fig, np.random.default_rng(42), data)
            self.assertEqual(set(summary["curves"]), {"coarse_b", "belief"})
            record = read(data / "ladder_reprobes.json")["conditions"]["variant_2"]
            axis = fig.axes[1]
            for line, target in zip(axis.lines, ("coarse_b", "belief")):
                steps, errors = reprobe_values(record, target)
                self.assertEqual(len(steps), 26)
                np.testing.assert_array_equal(line.get_xdata(), steps)
                np.testing.assert_allclose(line.get_ydata(), errors.mean(0))
            self.assertEqual(axis.lines[1].get_linestyle(), "--")
            self.assertIn("Full belief", axis.get_legend().get_texts()[1].get_text())
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
