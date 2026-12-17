"""Filter alignment and frozen-pair randomization contracts."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from reprobe import (
    VERSION, aggregate, coarse_filter, control_fit_seed, fit_control, lumped_model,
    modified_history, output_path, previous_primary, representative_seed, run_job,
    selected_indices, worker_cpus, write,
)


class ReprobeTests(unittest.TestCase):
    def test_worker_count_respects_available_affinity(self):
        with patch("reprobe.os.sched_getaffinity", return_value={3, 7}):
            self.assertEqual(worker_cpus(1), [3])
            self.assertEqual(worker_cpus(2), [3, 7])
            self.assertEqual(worker_cpus(8), [3, 7])
            for count in (0, -1):
                with self.assertRaisesRegex(ValueError, "positive"):
                    worker_cpus(count)
        with patch("reprobe.os.sched_getaffinity", return_value=set()):
            with self.assertRaisesRegex(ValueError, "no CPUs"):
                worker_cpus(8)

    def setUp(self):
        self.process = {
            "initial": [1 / 3] * 3,
            "emission": [[.1125, .0375, .85], [.0375, .1125, .85], [0, 0, 1]],
            "transitions": [[[.995505, .002495, .002], [.002495, .995505, .002], [.005, .005, .99]],
                            [[.8, .1, .1], [.1, .8, .1], [.1, .1, .8]]],
        }
        self.obs = np.zeros((2, 8, 5))
        for episode in range(2):
            for t in range(8):
                self.obs[episode, t, (t + episode) % 3] = 1
                if t:
                    self.obs[episode, t, 3 + t % 2] = 1

    def test_coarse_matches_independent_full_filter(self):
        coarse = coarse_filter(self.obs, self.process)
        for i, episode in enumerate(self.obs):
            b = np.array(self.process["initial"])
            for t, obs in enumerate(episode):
                if t:
                    b = b @ np.array(self.process["transitions"])[obs[3:].argmax()]
                b *= np.array(self.process["emission"])[:, obs[:3].argmax()]
                b /= b.sum()
                self.assertAlmostEqual(coarse[i, t], b[2], places=14)

    def test_reject_nonlumpable(self):
        self.process["transitions"][0][1] = [.1, .8, .1]
        with self.assertRaisesRegex(ValueError, "not strongly lumpable"):
            lumped_model(self.process)

    def test_shuffle_preserves_pairs_and_reset(self):
        modified = modified_history(self.obs, "shuffle_control", 42, [8, 5])
        np.testing.assert_array_equal(modified[:, 0], self.obs[:, 0])
        for i, length in enumerate([8, 5]):
            self.assertCountEqual(map(tuple, modified[i, 1:length]), map(tuple, self.obs[i, 1:length]))
        np.testing.assert_array_equal(modified[1, 5:], self.obs[1, 5:])

    def test_random_pairs_from_valid_split_pool(self):
        modified = modified_history(self.obs, "random_input_control", 42, [8, 5])
        pool = set(map(tuple, np.concatenate([self.obs[0, 1:8], self.obs[1, 1:5]])))
        for i, length in enumerate([8, 5]):
            self.assertTrue(all(tuple(x) in pool for x in modified[i, 1:length]))
            self.assertIn(tuple(modified[i, 0]), set(map(tuple, self.obs[:, 0])))

    def test_empty_and_invalid(self):
        with self.assertRaises(ValueError):
            modified_history(np.empty((0, 0, 5)), "shuffle_control", 42)
        with self.assertRaises(ValueError):
            modified_history(self.obs, "unknown", 42)

    def test_checkpoint_subset(self):
        self.assertEqual(len(selected_indices(5)), 26)
        self.assertEqual(len(selected_indices(10)), 16)
        self.assertEqual(selected_indices(5)[:6], [0, 1, 2, 3, 4, 5])
        self.assertEqual(selected_indices(5)[-2:], [100, 101])

    def test_random_pool_excludes_truncated_suffix(self):
        self.obs[1, 5:] = -999
        modified = modified_history(self.obs, "random_input_control", 42, [8, 5])
        self.assertFalse(np.any(modified[0] == -999))
        self.assertFalse(np.any(modified[1, :5] == -999))

    def test_paired_median_seed_rule(self):
        snapshot = {"conditions": {
            "first": {"seeds": {str(s): {"errors": {"belief": [e]}}
                                  for s, e in [(42, .1), (43, .2), (44, .3)]}},
            "second": {"seeds": {str(s): {"errors": {"belief": [e]}}
                                   for s, e in [(42, .3), (43, .2), (44, .1)]}},
        }}
        seed, ranks = representative_seed(snapshot)
        self.assertEqual(seed, 43)
        self.assertEqual(ranks["first"]["43"], 1)

    def test_resumes_matching_output_without_loading_checkpoint(self):
        with TemporaryDirectory() as directory:
            task = {"scratch": directory, "run_id": "test", "step": 0}
            write(output_path(task), {"version": VERSION})
            self.assertTrue(run_job(task)["cached"])

    def test_rejects_incompatible_cache(self):
        with TemporaryDirectory() as directory:
            task = {"scratch": directory, "run_id": "test", "step": 0}
            write(output_path(task), {"version": "old"})
            with self.assertRaisesRegex(ValueError, "incompatible cached result"):
                run_job(task)
            with self.assertRaisesRegex(ValueError, "incompatible cached result"):
                aggregate([task], {}, 5)

    def test_rejects_missing_aggregate_output(self):
        with TemporaryDirectory() as directory:
            self.assertTrue(Path(directory).is_dir())
            task = {"scratch": directory, "run_id": "test", "step": 0}
            with self.assertRaisesRegex(ValueError, "missing output"):
                aggregate([task], {}, 5)

    def test_original_control_cv_seed_offsets(self):
        self.assertEqual(control_fit_seed("ladder", 42, "belief", 0), 43)
        self.assertEqual(control_fit_seed("ladder", 42, "belief", 1), 44)
        self.assertEqual(control_fit_seed("reward_factors", 42, "factor_1", 0), 43)
        self.assertEqual(control_fit_seed("reward_factors", 42, "factor_2", 1), 44)

    def test_grouped_control_matches_historical_helper(self):
        from analysis.probes.controls import fit_grouped_affine, score_prediction
        rng = np.random.default_rng(42)
        x, z = rng.normal(size=(60, 4)), rng.normal(size=(25, 4))
        y, target = x[:, :2] + .1*rng.normal(size=(60, 2)), z[:, :2]
        groups = np.repeat(np.arange(6), 10)
        result = fit_control(x, z, y, target, groups, 43)
        weight, bias, fit = fit_grouped_affine(x, y, groups, seed=43)
        score = score_prediction(z@weight+bias, target)
        self.assertEqual(result["error"], score["normalized_mse"])
        self.assertEqual(result["fit"], fit)
        for validation in fit["fold_validation_groups"]:
            self.assertTrue(set(validation).issubset(set(groups)))
        with self.assertRaises(ValueError):
            fit_control(x, z, y, target, np.zeros(60, dtype=int), 43)
        with self.assertRaises(ValueError):
            fit_control(x[:0], z, y[:0], target, groups[:0], 43)

    def test_legacy_primary_cache_preserved(self):
        with TemporaryDirectory() as directory:
            task = {"scratch": directory, "run_id": "test", "step": 0}
            self.assertIsNone(previous_primary(task))
            path = Path(directory)/"jobs"/"test"/"step_0000000000.json"
            expected = {"version": "pn2-reprobe-v1", "scalars": {"rho": {"error": .1}}}
            write(path, expected)
            self.assertEqual(previous_primary(task), expected)
            self.assertNotEqual(output_path(task), path)
            write(path, {"version": "incompatible"})
            with self.assertRaises(ValueError):
                previous_primary(task)


if __name__ == "__main__":
    unittest.main()
