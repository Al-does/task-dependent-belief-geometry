"""Study isolation and epsilon-02 filtering regression tests."""

from copy import deepcopy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from audit_study import quotient_audit, reward_audit
from reprobe import VERSION, aggregate, coarse_filter, output_path, previous_primary, run_job, tasks, write
from studies import PROFILES

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "figures"))
import plot_persistent_nuisance_v2_final as figures


class StudyTests(unittest.TestCase):
    def test_study_tasks_and_simplexes_are_isolated(self):
        for study in ("v2", "eps02"):
            profile = PROFILES[study]
            with TemporaryDirectory() as directory:
                data_dir = Path(directory)
                for family in ("ladder", "reward_factors"):
                    payload = json.loads((PROFILES["eps02"]["data_dir"] / f"{family}_trajectories.json").read_text())
                    payload["source"]["git_commit"] = profile["source_commit"]
                    for record in payload["conditions"].values():
                        for run in record["seeds"].values():
                            run["results_path"] = run["results_path"].replace(PROFILES["eps02"][family], profile[family])
                    write(data_dir / f"{family}_trajectories.json", payload)
                jobs, selection = tasks(Path("/source"), Path("/scratch"), 5, data_dir)
            self.assertEqual(len(jobs), 1950)
            self.assertEqual(selection["representative_seed"], 46)
            self.assertEqual({job["source_commit"] for job in jobs}, {profile["source_commit"]})
            for job in jobs:
                self.assertNotIn("cont4b", job["results_path"])
                self.assertTrue(job["results_path"].startswith("experiments/" + profile[job["family"]] + "/"))
            simplexes = [job["simplex"] for job in jobs if "simplex" in job]
            self.assertEqual(len(simplexes), 3)
            self.assertTrue(all(Path(path).parent == data_dir for path in simplexes))
        self.assertNotEqual(PROFILES["v2"]["data_dir"], PROFILES["eps02"]["data_dir"])

    def test_source_revision_is_part_of_cache_contract(self):
        with TemporaryDirectory() as directory:
            task = {"scratch": directory, "run_id": "run", "step": 0, "source_commit": "b3db18a1"}
            for source in ({}, {"source_commit": "33498f64"}):
                write(output_path(task), {"version": VERSION, **source})
                with self.assertRaisesRegex(ValueError, "source revision differs"):
                    run_job(task)
                with self.assertRaisesRegex(ValueError, "source revision differs"):
                    aggregate([task], {}, 5)
            write(output_path(task), {"version": VERSION, "source_commit": "b3db18a1"})
            self.assertTrue(run_job(task)["cached"])

    def test_legacy_v2_caches_still_resume_but_not_for_eps02(self):
        with TemporaryDirectory() as directory:
            task = {"scratch": directory, "run_id": "run", "step": 0, "source_commit": "33498f64"}
            write(output_path(task), {"version": VERSION})
            self.assertTrue(run_job(task)["cached"])
            legacy = Path(directory) / "jobs" / "run" / "step_0000000000.json"
            write(legacy, {"version": "pn2-reprobe-v1", "scalars": {}})
            self.assertIsNotNone(previous_primary(task))
            self.assertIsNone(previous_primary({**task, "source_commit": "b3db18a1"}))

    def test_quotient_exact_for_merged_observations_not_fine_observations(self):
        process = {
            "initial": [1/3] * 3,
            "transitions": [[[.995505, .002495, .002], [.002495, .995505, .002], [.005, .005, .99]]],
            "emission": [[.1125, .0375, .85], [.0375, .1125, .85], [.01, .01, .98]],
        }
        self.assertTrue(quotient_audit(process)["applicable"])
        tokens = [0, 0, 0, 1, 2, 2, 0, 1]
        observations = np.zeros((1, len(tokens), 4))
        observations[0, np.arange(len(tokens)), tokens] = 1
        observations[0, 1:, 3] = 1
        coarse = coarse_filter(observations, process)[0]
        full, merged = np.array(process["initial"]), np.array(process["initial"])
        fine_values = []
        for index, token in enumerate(tokens):
            if index:
                full = full @ process["transitions"][0]
                merged = merged @ process["transitions"][0]
            emissions = np.array(process["emission"])
            full *= emissions[:, token]
            full /= full.sum()
            merged *= emissions[:, :2].sum(1) if token != 2 else emissions[:, 2]
            merged /= merged.sum()
            self.assertAlmostEqual(coarse[index], merged[2], places=14)
            fine_values.append(full[2])
        self.assertGreater(np.max(np.abs(coarse - fine_values)), .001)
        nonlumpable = deepcopy(process)
        nonlumpable["transitions"][0][1] = [.1, .8, .1]
        result = quotient_audit(nonlumpable)
        self.assertFalse(result["applicable"])
        self.assertGreater(result["transition_class_gaps_by_action"][0], 0)

    def test_reward_summary_and_invalid_inputs(self):
        values = {str(seed): 1. for seed in range(42, 57)}
        values["42"] = 0.
        result = reward_audit(values)
        self.assertEqual(result["low_reward_seeds"], ["42"])
        self.assertAlmostEqual(result["sample_sd"], np.std(list(values.values()), ddof=1))
        self.assertEqual(reward_audit({"42": 1., "43": 1.})["low_reward_seeds"], [])
        for values in ({}, {"42": 1.}, {"42": 1., "43": float("nan")}):
            with self.assertRaises(ValueError):
                reward_audit(values)

    def test_aggregate_weights_coarse_rows_and_retains_archived_scores(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = []
            for seed, mean, count, error in ((42, .1, 1, .2), (43, .3, 3, .3)):
                task = {"scratch": directory, "run_id": str(seed), "step": 2012217344,
                        "family": "ladder", "condition": "arm", "seed": seed,
                        "source_commit": "b3db18a1"}
                row = {"version": VERSION, "source_commit": "b3db18a1", "condition": "arm",
                       "family": "ladder", "seed": seed, "checkpoint_step": 2012217344,
                       "scalars": {"belief": {"error": error}}, "controls": {},
                       "saved_belief_error": .4, "belief_error_abs_difference": .4-error,
                       "coarse_rho_test_mean_abs_difference": mean, "coarse_rho_test_rows": count,
                       "coarse_rho_test_max_abs_difference": .5}
                write(output_path(task), row)
                jobs.append(task)
            write(root / "ladder_trajectories.json", {"conditions": {"arm": {"seeds": {
                str(seed): {"errors": {"belief": [.4]}} for seed in (42, 43)}}}})
            write(root / "reward_factors_trajectories.json", {"conditions": {}})
            with patch("reprobe.version", return_value="test"), redirect_stdout(io.StringIO()):
                aggregate(jobs, {"representative_seed": 42}, 5, root)
            result = json.loads((root / "reprobe_summary.json").read_text())
            self.assertAlmostEqual(result["coarse_rho_test_mean_abs_difference"], .25)
            self.assertEqual(result["coarse_rho_mean_test_rows"], 4)
            self.assertEqual(result["coarse_rho_mean_covered_jobs"], 2)
            self.assertEqual(result["saved_cpu_full_belief_comparison"]["maximum"]["seed"], 42)
            self.assertEqual(result["final_means"]["arm"]["archived"]["belief"], .4)
            self.assertEqual(result["protocol"]["source_commit"], "b3db18a1")

    def test_coarse_annotation_only_for_numerical_coincidence(self):
        for difference in (1e-7, .2):
            data = {"conditions": {"variant_2": {"seeds": {str(seed): [
                {"checkpoint_step": step, "scalars": {"rho": {"error": .5}, "coarse_b": {"error": .4}},
                 "coarse_rho_test_max_abs_difference": difference} for step in (0, 2012217344)]
                for seed in range(42, 57)}}}}
            fig = figures.plt.figure()
            try:
                with patch.object(figures, "load", return_value=data), patch.object(figures, "BOOTSTRAP_RESAMPLES", 20):
                    figures.coarse(fig, np.random.default_rng(42), Path("/eps-data"))
                annotations = [text.get_text() for text in fig.texts if text.get_text().startswith("max")]
                self.assertEqual(bool(annotations), difference < 1e-6)
                self.assertEqual(len(fig.axes[-1].lines), 2)
            finally:
                figures.plt.close(fig)

    def test_render_writes_summary_only_in_selected_study(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(PROFILES["eps02"], {"data_dir": root}), patch.object(figures, "ladder", return_value={}) as draw:
                figures.render("ladder", root / "figure.pdf", "eps02")
            self.assertEqual(draw.call_args.args[2], root)
            summary = json.loads((root / "ladder_final_figure_summary.json").read_text())
            self.assertEqual(summary["source_commit"], "b3db18a1")
            self.assertEqual(summary["bootstrap_resamples"], 50000)


if __name__ == "__main__":
    unittest.main()
