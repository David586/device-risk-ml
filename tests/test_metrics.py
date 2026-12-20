import numpy as np
import pytest

from device_risk.metrics import (
    assert_unique_device_queue,
    bootstrap_precision_delta,
    evaluate_queue_policy,
    queue_composition,
    queue_group_breakdown,
    rank_scores,
    sample_share_mix,
    select_latest_state_per_id,
    select_queue_alerts,
    top_k_count,
)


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


def test_latest_state_keeps_one_row_per_device():
    ids = np.array(["a", "b", "a", "c", "b", "a"])
    times = np.array([10.0, 5.0, 30.0, 7.0, 9.0, 20.0])
    labels = np.array([1, 0, 0, 1, 1, 1])
    chosen = select_latest_state_per_id(np.arange(len(ids)), ids, times)
    assert list(ids[chosen]) == ["a", "b", "c"]
    assert list(times[chosen]) == [30.0, 9.0, 7.0]
    # The rule ignores labels: flipping them cannot change the chosen rows.
    chosen_again = select_latest_state_per_id(np.arange(len(ids)), ids, times)
    np.testing.assert_array_equal(chosen, chosen_again)
    assert labels[chosen].tolist() == [0, 1, 1]


def test_unique_device_queue_has_no_repeated_ids():
    ids = np.array(["k0", "k1", "k2", "k3", "k4", "k5", "k6", "n0", "n0", "n1", "n2", "n2", "n3"])
    times = np.array([1, 1, 1, 1, 1, 1, 1, 10, 20, 5, 8, 9, 4], dtype=float)
    known = np.arange(7)
    new = np.arange(7, 13)
    unique_new = select_latest_state_per_id(new, ids, times)
    mixed = sample_share_mix(known, unique_new, new_share=0.30, seed=42, ids=ids)
    groups = np.where(np.isin(mixed, unique_new), "new", "known")
    composition = assert_unique_device_queue(ids[mixed], groups)
    assert composition["rows"] == composition["unique_ids"]
    assert composition["new_unique_ids"] == 3
    assert composition["known_unique_ids"] == 7
    assert composition["new_device_share"] == pytest.approx(0.30, abs=0.02)


def test_share_mix_does_not_duplicate_when_unique_devices_are_scarce():
    ids = np.array([f"k{i}" for i in range(20)] + [f"n{i}" for i in range(4)])
    known = np.arange(20)
    new = np.arange(20, 24)
    mixed = sample_share_mix(known, new, new_share=0.30, seed=42, ids=ids)
    groups = np.where(np.isin(mixed, new), "new", "known")
    composition = queue_composition(ids[mixed], groups)
    assert composition["new_unique_ids"] == 4
    assert composition["duplicate_id_rows"] == 0
    assert composition["known_unique_ids"] == 9
    assert composition["new_device_share"] == pytest.approx(4 / 13, abs=1e-9)


def test_share_mix_is_independent_of_row_order():
    ids = np.array([f"k{i}" for i in range(40)] + [f"n{i}" for i in range(40)])
    known = np.arange(40)
    new = np.arange(40, 80)
    first = sample_share_mix(known, new, new_share=0.30, seed=7, ids=ids)
    shuffled = np.random.default_rng(1).permutation(len(ids))
    shuffled_ids = ids[shuffled]
    inverse = np.empty(len(ids), dtype=int)
    inverse[shuffled] = np.arange(len(ids))
    second = sample_share_mix(inverse[known], inverse[new], new_share=0.30, seed=7, ids=shuffled_ids)
    assert set(ids[first]) == set(shuffled_ids[second])


def test_latest_state_is_independent_of_row_order():
    ids = np.array(["b", "a", "b", "a", "c"])
    times = np.array([3.0, 1.0, 8.0, 4.0, 2.0])
    first = select_latest_state_per_id(np.arange(len(ids)), ids, times)
    order = np.array([4, 2, 0, 3, 1])
    shuffled_ids = ids[order]
    shuffled_times = times[order]
    second = select_latest_state_per_id(np.arange(len(order)), shuffled_ids, shuffled_times)
    assert set(zip(ids[first], times[first])) == set(zip(shuffled_ids[second], shuffled_times[second]))


def test_queue_group_breakdown_uses_one_shared_budget():
    y = np.array([1, 0, 1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.2, 0.1, 0.7, 0.6])
    ids = np.array(["a", "b", "c", "d", "e", "f"])
    groups = np.array(["known", "known", "new", "new", "known", "new"])
    result = queue_group_breakdown(y, scores, ids, groups, alert_rate=0.50)
    assert result["k"] == 3
    assert result["groups"]["known"]["alerts"] + result["groups"]["new"]["alerts"] == 3
    assert result["groups"]["known"]["found_events"] == 2


def test_bootstrap_precision_delta_is_deterministic_and_paired():
    y = np.array([1, 1, 0, 0, 1, 0, 1, 0, 1, 0])
    ids = np.array(["a", "a", "b", "b", "c", "d", "e", "f", "g", "h"])
    scores_a = np.array([0.9, 0.8, 0.1, 0.2, 0.7, 0.3, 0.6, 0.4, 0.55, 0.45])
    scores_b = scores_a.copy()
    first = bootstrap_precision_delta(y, scores_a, scores_b, ids, n_bootstrap=50, seed=42)
    second = bootstrap_precision_delta(y, scores_a, scores_b, ids, n_bootstrap=50, seed=42)
    assert first == second
    assert first["delta_b_minus_a"] == 0.0
    assert first["delta_ci_low"] == 0.0
    assert first["delta_ci_high"] == 0.0
    assert first["cluster_by_id"] is True


def test_hybrid_queue_reserves_budget_for_new_devices():
    scores = np.array([0.99, 0.98, 0.97, 0.96, 0.20, 0.19, 0.18, 0.17, 0.16, 0.15])
    ids = np.array([f"id{i}" for i in range(10)])
    groups = np.array(["known"] * 4 + ["new"] * 6)
    global_alerts = select_queue_alerts(scores, ids, groups, alert_rate=0.40, policy="global")
    assert int(global_alerts.sum()) == 4
    assert int((global_alerts & (groups == "new")).sum()) == 0
    hybrid = select_queue_alerts(
        scores, ids, groups, alert_rate=0.40, policy="hybrid", min_new_budget_share=0.50,
    )
    assert int(hybrid.sum()) == 4
    assert int((hybrid & (groups == "new")).sum()) == 2
    grouped = evaluate_queue_policy(
        np.array([1, 1, 1, 0, 1, 0, 1, 0, 0, 0]),
        scores, ids, groups, alert_rate=0.40, policy="group",
    )
    assert grouped["k"] == 4
    assert grouped["groups"]["new"]["alerts"] + grouped["groups"]["known"]["alerts"] == 4
    assert grouped["groups"]["new"]["alerts"] == 2
