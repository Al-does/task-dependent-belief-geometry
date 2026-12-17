import json

from experiments.two_factor_coupled_moving_reward_steering_v2_jax_2026_11 import action_map_table as m

TRAINING = {"state_1": "positive", "state_2": "negative", "state_3": "noop"}
MIRROR = {"state_1": ["negative"], "state_2": ["positive"], "state_3": ["positive", "negative"]}
ALL = list(m.ACTION_LABELS)


def test_committed_table_matches_driver():
    committed = json.loads(m.OUTPUT.read_text())
    assert set(committed.pop("provenance")) == {"experiment", "python", "jax", "numpy"}
    assert committed == json.loads(json.dumps(m.table()))


def test_table_matches_manuscript_claims():
    table = m.table()
    assert table["source_transitions_match_q_table"]
    assert table["factor_2_action_independent_of_factor_1_state"]
    assert table["factor_1_action_independent_of_factor_2_state"]
    assert table["switch_steps"] == {"factor_1": [1023], "factor_2": [250, 496, 762, 1023]}
    assert table["factor_2_switch_lead_steps"] == [6, 16, 6]
    for state, action in TRAINING.items():
        assert [(r["steps"], r["optimal"]) for r in table["factor_1"][state]] == [
            ([0, 1022], [action]), ([1023, 1023], ALL)]
        assert [(r["steps"], r["optimal"]) for r in table["factor_2"][state]] == [
            ([0, 249], [action]), ([250, 495], MIRROR[state]), ([496, 761], [action]),
            ([762, 1022], MIRROR[state]), ([1023, 1023], ALL)]
