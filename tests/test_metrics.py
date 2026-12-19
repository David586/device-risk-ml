import numpy as np
import pytest

from device_risk.metrics import queue_group_breakdown, rank_scores, sample_share_mix, top_k_count


def test_alert_rate_is_a_hard_upper_budget():
    assert top_k_count(101, alert_rate=0.10) == 10
    assert top_k_count(5, alert_rate=0.10) == 0


def test_top_k_is_capped_by_population():
    assert top_k_count(10, top_k=100) == 10


def test_invalid_alert_rates_rejected():
    for rate in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            top_k_count(100, alert_rate=rate)


def test_ranking_ties_are_deterministic_by_id():
    ranks, order = rank_scores(np.array([0.5, 0.5, 0.9]), np.array(["b", "a", "c"]))
    assert list(order) == [2, 1, 0]
    assert list(ranks) == [3, 2, 1]


def test_share_mix_keeps_requested_new_device_share():
    known = np.arange(70)
    new = np.arange(100, 200)
    mixed = sample_share_mix(known, new, new_share=0.30, seed=42)
    assert set(mixed).issuperset(set(known))
    assert np.isin(mixed, new).sum() == 30
    again = sample_share_mix(known, new, new_share=0.30, seed=42)
    np.testing.assert_array_equal(mixed, again)


def test_queue_group_breakdown_uses_one_shared_budget():
    y = np.array([1, 0, 1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.2, 0.1, 0.7, 0.6])
    ids = np.array(["a", "b", "c", "d", "e", "f"])
    groups = np.array(["known", "known", "new", "new", "known", "new"])
    result = queue_group_breakdown(y, scores, ids, groups, alert_rate=0.50)
    assert result["k"] == 3
    assert result["groups"]["known"]["alerts"] + result["groups"]["new"]["alerts"] == 3
    assert result["groups"]["known"]["found_events"] == 2
