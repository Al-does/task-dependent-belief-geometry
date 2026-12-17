import json

import pytest

from experiments.within_class_belief_probes_2026_11.eps02_scalar_contrasts import OUTPUT, SOURCE, STUDY, build


def close(actual, expected):
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(close(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(map(close, actual, expected))
    if isinstance(expected, float):
        return actual == pytest.approx(expected, rel=0, abs=1e-12)
    return actual == expected


def test_recomputed_contrasts_equal_committed_results_and_stored_belief_difference():
    result, committed = build(), json.loads(OUTPUT.read_text())
    assert result.pop("versions").keys() == committed.pop("versions").keys()
    assert close(json.loads(json.dumps(result)), committed)
    assert OUTPUT.read_text() == json.dumps(json.loads(OUTPUT.read_text()), indent=2, sort_keys=True)+"\n"
    assert result["validation"] == {"belief_difference_mean_ci95_max_abs_error": pytest.approx(0, abs=1e-12),
                                    "stored_mean_ci95_max_abs_error": pytest.approx(0, abs=1e-12)}
    report = json.loads(SOURCE.read_text())
    assert sum(r["study"] != STUDY for r in report["runs"]) == 3
    for variant, group in result["conditions"].items():
        stored = report["aggregates"][variant]["all_seed_descriptive"]
        belief = group["targets"]["belief"]
        assert group["seeds"] == list(range(42, 57))
        assert belief["difference"] == pytest.approx(
            {k: stored["metrics"]["final_minus_matched_init"][k] for k in ("mean", "ci95")}, rel=0, abs=1e-12)
        assert belief["positive_seeds"] == stored["positive_final_minus_matched_init"]
        for target in group["targets"].values():
            assert target["n_seeds"] == 15 and 0 <= target["positive_seeds"] <= 15
            assert target["difference"]["mean"] == pytest.approx(target["trained"]["mean"]-target["matched_init"]["mean"], abs=1e-12)
            assert target["difference"]["ci95"][0] <= target["difference"]["mean"] <= target["difference"]["ci95"][1]
