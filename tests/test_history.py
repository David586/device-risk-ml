import numpy as np
import pandas as pd
import pytest

from device_risk.history import (
    ANCHOR_COL,
    LABEL_HORIZON,
    T1_MAX_GAP,
    TIME_VARYING_COLUMNS,
    audit_reconstructed_labels,
    check_label_rule,
    device_group_masks,
    profile_history_representativeness,
    reconstruct_history,
    summarize_history_coverage,
)
from device_risk.metrics import select_latest_state_per_id
from device_risk.schema import EVENT_COLS


def _device(device_id: str, event_times: dict[str, int], data16: int) -> dict:
    row = {"id": device_id, **{col: 0 for col in EVENT_COLS}}
    row.update(event_times)
    row.update({
        "data16": data16,
        "data17": data16 - max(event_times.values()),
        "data18": min(event_times.values()) - 500,
        **{f"flag{i}": 1 for i in range(1, 20)},
        "add1": 0.0,
        "add2": 100.0,
    })
    return row


@pytest.fixture
def later_snapshot() -> pd.DataFrame:
    return pd.DataFrame([
        # Gaps 1000 and 100: only the state after the second event has an observed next event.
        _device("a", {"data1": 20000, "data2": 21000, "data3": 21100}, 21150),
        # Gap 100: the next event is 11..100 after the cut, so the label depends on the gap.
        _device("b", {"data1": 20000, "data2": 20100, "data7": 20500}, 20540),
        # Gap 400: the next event is always beyond the horizon.
        _device("c", {"data4": 20000, "data5": 20400, "data8": 21200}, 21230),
        # Two events: no state with two past events and an observed future event.
        _device("d", {"data1": 20000, "data2": 20300}, 20350),
    ])


def test_reconstructed_rows_contain_only_past_events(later_snapshot):
    history = reconstruct_history(later_snapshot, seed=42)
    events = history[EVENT_COLS].to_numpy()
    assert (events.max(axis=1) < history["data16"].to_numpy()).all()
    assert ((events > 0).sum(axis=1) >= 2).all()
    recency = history["data16"] - events.max(axis=1)
    assert recency.between(1, T1_MAX_GAP).all()
    assert (history["data16"] >= history["data18"]).all()


def test_label_boundary_is_inclusive_at_horizon():
    snapshot = pd.DataFrame([
        _device("inside", {"data1": 20000, "data2": 20100, "data3": 20100 + 1 + LABEL_HORIZON}, 21000),
        _device("outside", {"data1": 20000, "data2": 20100, "data3": 20100 + 1 + LABEL_HORIZON + 1}, 21000),
    ])
    history = reconstruct_history(snapshot, seed=42, max_gap=1)
    labels = history.set_index("id")["label"]
    cuts = history.set_index("id")["data16"]
    assert int(cuts["inside"]) == 20101
    assert int(cuts["outside"]) == 20101
    assert int(labels["inside"]) == 1
    assert int(labels["outside"]) == 0


def test_label_is_next_event_within_horizon(later_snapshot):
    history = reconstruct_history(later_snapshot, seed=42)
    later = later_snapshot.set_index("id")
    for row in history.itertuples():
        source = later.loc[row.id, EVENT_COLS].to_numpy(dtype=float)
        future = source[(source > 0) & (source >= row.data16)]
        assert len(future) > 0
        assert row.label == int(future.min() - row.data16 <= LABEL_HORIZON)
    labels = history.set_index("id")["label"]
    assert labels["a"] == 1
    # 400 - gap: inside the horizon only for the larger gaps.
    gap_b = int(history.set_index("id").loc["b", "data16"]) - 20100
    assert labels["b"] == int(400 - gap_b <= LABEL_HORIZON)
    assert labels["c"] == 0
    assert "d" not in labels.index


def test_negative_labels_require_a_fully_observed_horizon(later_snapshot):
    history = reconstruct_history(later_snapshot, seed=42)
    audit = audit_reconstructed_labels(history, later_snapshot)
    assert audit["ok"] is True
    assert audit["rows_without_next_event"] == 0
    assert audit["negative_incomplete_horizon"] == 0
    assert audit["states_after_last_event"] == 0
    later = later_snapshot.set_index("id")
    negatives = history[history["label"] == 0]
    assert not negatives.empty
    for row in negatives.itertuples():
        observation_end = int(later.loc[row.id, "data16"])
        source = later.loc[row.id, EVENT_COLS].to_numpy(dtype=float)
        future = source[(source > 0) & (source >= row.data16)]
        assert len(future) > 0
        assert future.min() - row.data16 > LABEL_HORIZON
        assert observation_end >= row.data16 + LABEL_HORIZON
    # Device d has no later event after its last state, so a censored zero is never created.
    assert "d" not in set(history["id"])
    last_event_c = int(later_snapshot.set_index("id").loc["c", EVENT_COLS].max())
    observation_end_c = int(later_snapshot.set_index("id").loc["c", "data16"])
    assert observation_end_c < last_event_c + LABEL_HORIZON


def test_time_varying_columns_are_blanked(later_snapshot):
    history = reconstruct_history(later_snapshot, seed=42)
    assert history[list(TIME_VARYING_COLUMNS)].isna().all().all()
    assert history["flag1"].eq(1).all()


def test_snapshot_label_is_never_read(later_snapshot):
    without = reconstruct_history(later_snapshot, seed=42)
    with_zero = reconstruct_history(later_snapshot.assign(label=0), seed=42)
    with_one = reconstruct_history(later_snapshot.assign(label=1), seed=42)
    pd.testing.assert_frame_equal(without, with_zero)
    pd.testing.assert_frame_equal(without, with_one)


def test_reconstruction_is_deterministic(later_snapshot):
    first = reconstruct_history(later_snapshot, seed=7)
    second = reconstruct_history(later_snapshot, seed=7)
    pd.testing.assert_frame_equal(first, second)
    assert first.groupby("id")[ANCHOR_COL].apply(lambda s: s.is_monotonic_increasing).all()


def test_empty_history_keeps_schema(later_snapshot):
    history = reconstruct_history(later_snapshot[later_snapshot["id"] == "d"], seed=42)
    assert history.empty
    assert "label" in history.columns


def test_check_label_rule_replays_earlier_snapshot():
    later = pd.DataFrame([
        _device("a", {"data1": 20000, "data2": 21000, "data3": 21100}, 21150),
        _device("b", {"data1": 20000, "data2": 20100, "data7": 20500}, 20540),
    ])
    earlier = pd.DataFrame([
        {**_device("a", {"data1": 20000, "data2": 21000}, 21050), "label": 1},
        # Next event at 20500 is 380 after the cut: beyond the horizon.
        {**_device("b", {"data1": 20000, "data2": 20100}, 20120), "label": 0},
    ])
    result = check_label_rule(earlier, later)
    assert result == {"common_devices": 2, "events_replayed_share": 1.0, "label_rule_agreement": 1.0}

    broken = earlier.assign(label=[0, 0])
    assert check_label_rule(broken, later)["label_rule_agreement"] == 0.5


def test_history_coverage_counts_excluded_devices_without_reading_label(later_snapshot):
    history = reconstruct_history(later_snapshot, seed=42)
    coverage = summarize_history_coverage(later_snapshot, history)
    assert coverage["snapshot_devices"] == 4
    assert coverage["history_devices"] == history["id"].nunique()
    assert coverage["excluded_devices"] == 4 - coverage["history_devices"]
    assert coverage["excluded_fewer_than_min_events"] == 0
    labeled = summarize_history_coverage(later_snapshot.assign(label=1), history)
    assert labeled == coverage
    assert "d" not in set(history["id"])
    profile = profile_history_representativeness(later_snapshot, history)
    labeled_profile = profile_history_representativeness(later_snapshot.assign(label=1), history)
    assert profile == labeled_profile
    assert profile["covered"]["devices"] == coverage["history_devices"]
    assert profile["excluded"]["devices"] == coverage["excluded_devices"]
    if coverage["history_devices"]:
        assert profile["last_state_vs_snapshot"]["share_last_state_equals_snapshot"] == 0.0


def test_latest_reconstructed_state_is_deterministic_and_ignores_label(later_snapshot):
    first = reconstruct_history(later_snapshot, seed=42)
    second = reconstruct_history(later_snapshot.assign(label=1), seed=42)
    pd.testing.assert_frame_equal(first, second)
    chosen = select_latest_state_per_id(
        np.arange(len(first)), first["id"].to_numpy(), first["data16"].to_numpy(),
    )
    chosen_again = select_latest_state_per_id(
        np.arange(len(second)), second["id"].to_numpy(), second["data16"].to_numpy(),
    )
    np.testing.assert_array_equal(chosen, chosen_again)
    latest = first.iloc[chosen].set_index("id")["data16"]
    snapshot = later_snapshot.set_index("id")["data16"]
    common = latest.index.intersection(snapshot.index)
    assert (latest.loc[common] < snapshot.loc[common]).all()
    shuffled = first.sample(frac=1.0, random_state=0).reset_index(drop=True)
    shuffled_chosen = select_latest_state_per_id(
        np.arange(len(shuffled)), shuffled["id"].to_numpy(), shuffled["data16"].to_numpy(),
    )
    assert set(shuffled.iloc[shuffled_chosen]["id"]) == set(latest.index)
    assert (
        shuffled.iloc[shuffled_chosen].set_index("id")["data16"].sort_index().tolist()
        == latest.sort_index().tolist()
    )


def test_device_group_masks_never_split_a_device():
    ids = pd.Series(np.repeat([f"dev{i}" for i in range(200)], 3))
    masks = device_group_masks(ids, seed=42)
    stacked = np.vstack(list(masks.values()))
    assert (stacked.sum(axis=0) == 1).all()
    frame = pd.DataFrame({"id": ids, **masks})
    per_device = frame.groupby("id")[list(masks)].nunique()
    assert (per_device == 1).all().all()
    shares = {name: mask.mean() for name, mask in masks.items()}
    assert shares["fit"] == pytest.approx(0.70, abs=0.02)
    assert shares["calibration"] == pytest.approx(0.15, abs=0.02)
