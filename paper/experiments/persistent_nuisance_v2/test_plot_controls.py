"""Compatibility of the optional curve helper with committed control data."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "figures"))
from plot_persistent_nuisance_v2 import _controls, plt
from plot_persistent_nuisance_v2_final import load


class ControlSchemaTests(unittest.TestCase):
    def setUp(self):
        self.fig, self.axis = plt.subplots()
        self.seeds = list(map(str, range(42, 57)))
        self.indices = np.random.default_rng(42).integers(0, 15, size=(20, 15))

    def tearDown(self):
        plt.close(self.fig)

    def test_committed_control_schema(self):
        for family, condition, target in [("ladder", "variant_1", "belief"),
                                           ("reward_factors", "reward_both", "factor_2")]:
            data = load(f"{family}_reprobes.json")
            _controls(self.axis, data, condition, target, "black", self.indices, self.seeds)
            rows = data["conditions"][condition]["seeds"]
            expected = np.mean([[row["controls"]["random_input_control"][target]["error"]
                                 for row in rows[seed]] for seed in self.seeds], axis=0)
            np.testing.assert_allclose(self.axis.lines[-1].get_ydata(), expected)

    def test_empty_and_mismatched_grids(self):
        data = load("ladder_reprobes.json")
        for empty in (True, False):
            broken = deepcopy(data)
            rows = broken["conditions"]["variant_1"]["seeds"]
            if empty:
                rows["42"] = []
            else:
                rows["43"].pop()
            with self.assertRaises(ValueError):
                _controls(self.axis, broken, "variant_1", "belief", "black", self.indices, self.seeds)


if __name__ == "__main__":
    unittest.main()
