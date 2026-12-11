import numpy as np
import pytest

from device_risk.metrics import rank_scores, top_k_count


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
