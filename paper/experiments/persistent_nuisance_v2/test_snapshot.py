"""Contract tests for the compact PN2 snapshot adapter."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import snapshot


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.results = self.root / "experiments" / "study" / "arm_transformer" / "results"
        self.results.mkdir(parents=True)
        self.study = patch.dict(snapshot.STUDIES, {"test": (
            "study", {"arm": "Arm"}, ("belief",), "post_final_layer_norm")})
        self.study.start()
        self.addCleanup(self.study.stop)

    def populate(self):
        reports = [{"checkpoint_step": 19922944 * i,
                    "targets": {"belief": {"r_squared": 0.75}},
                    "policy": {"reward_per_step": 0.5,
                               "reward_components_per_step": [0.5]}} for i in range(102)]
        for seed in range(42, 57):
            directory = self.results / f"run-{seed}"
            directory.mkdir()
            for name, payload in {
                "resolved_recipe": {"seed": seed, "smoke": False,
                                    "representation": "post_final_layer_norm"},
                "condition_summary": {"checkpoint_reports": reports},
                "run_manifest": {"status": "completed", "git": {"commit": "abc"}},
            }.items():
                (directory / f"{name}.json").write_text(json.dumps(payload))

    def test_normal(self):
        self.populate()
        result = snapshot.snapshot(self.root, "test")
        arm = result["conditions"]["arm"]
        self.assertEqual(len(arm["seeds"]), 15)
        self.assertEqual(arm["checkpoint_steps"][0], 0)
        self.assertEqual(arm["checkpoint_steps"][-1], 2012217344)
        self.assertEqual(arm["seeds"]["42"]["errors"]["belief"], [0.25] * 102)
        self.assertEqual(arm["seeds"]["42"]["greedy_reward_per_step"], [0.5] * 102)

    def test_empty(self):
        with self.assertRaisesRegex(ValueError, "expected exactly seeds"):
            snapshot.snapshot(self.root, "test")

    def test_profile_selects_study_and_source_revision(self):
        self.populate()
        (self.root / "experiments" / "study").rename(self.root / "experiments" / "eps-study")
        with patch.dict(snapshot.PROFILES["eps02"], {"test": "eps-study"}):
            result = snapshot.snapshot(self.root, "test", "eps02")
        self.assertEqual(result["source"]["git_commit"], "b3db18a1")
        self.assertEqual(result["source"]["study"], "eps-study")
        self.assertEqual(len(result["conditions"]["arm"]["seeds"]), 15)

    def test_duplicate_seed(self):
        self.populate()
        path = self.results / "run-43" / "resolved_recipe.json"
        recipe = json.loads(path.read_text())
        recipe["seed"] = 42
        path.write_text(json.dumps(recipe))
        with self.assertRaisesRegex(ValueError, "duplicate seed"):
            snapshot.snapshot(self.root, "test")

    def test_bad_grid(self):
        self.populate()
        path = self.results / "run-42" / "condition_summary.json"
        summary = json.loads(path.read_text())
        summary["checkpoint_reports"][1]["checkpoint_step"] += 1
        path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "unexpected checkpoint grid"):
            snapshot.snapshot(self.root, "test")

    def test_invalid_error(self):
        self.populate()
        path = self.results / "run-42" / "condition_summary.json"
        summary = json.loads(path.read_text())
        summary["checkpoint_reports"][0]["targets"]["belief"]["r_squared"] = float("nan")
        path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "nonpositive or nonfinite"):
            snapshot.snapshot(self.root, "test")


if __name__ == "__main__":
    unittest.main()
