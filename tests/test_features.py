import numpy as np
import pandas as pd

from device_risk.features import build_features
from device_risk.schema import FLAG_COLS
from conftest import make_snapshot


def test_features_exclude_identifier_and_target(train_frame):
    X = build_features(train_frame)
    assert "id" not in X.columns
    assert "label" not in X.columns
    assert not any(c.startswith("Unnamed") for c in X.columns)
    assert len([c for c in FLAG_COLS if c in X.columns]) == len(FLAG_COLS)


def test_zero_event_is_absence_and_delta_is_missing(train_frame):
    row = train_frame.iloc[[0]].copy()
    row["data1"] = 0
    X = build_features(row)
    assert X.iloc[0]["data1_present"] == 0
    assert pd.isna(X.iloc[0]["data1_delta"])


def test_past_event_delta_is_relative_to_data16(train_frame):
    row = train_frame.iloc[[0]].copy()
    row["data16"] = 22000
    row["data1"] = 21750
    X = build_features(row)
    assert X.iloc[0]["data1_delta"] == 250
    assert X.iloc[0]["data1_future"] == 0


def test_future_event_is_flagged_and_delta_not_calculated(train_frame):
    row = train_frame.iloc[[0]].copy()
    row["data16"] = 22000
    row["data1"] = 22001
    X = build_features(row)
    assert X.iloc[0]["data1_future"] == 1
    assert pd.isna(X.iloc[0]["data1_delta"])


def test_shipped_features_omit_absolute_clocks(train_frame):
    X = build_features(train_frame)
    assert "device_age" in X.columns
    for column in ("snapshot_time", "power_on_time", "data17", "snapshot_reference"):
        assert column not in X.columns


def test_absolute_time_ablation_adds_clocks(train_frame):
    X = build_features(train_frame, include_absolute_time=True)
    assert "snapshot_time" in X.columns
    assert "snapshot_reference" in X.columns


def test_all_categorical_flags_are_strings(train_frame):
    X = build_features(train_frame)
    assert all(X[c].dtype == object for c in FLAG_COLS)
    assert X.loc[0, "flag18"] == str(int(train_frame.loc[0, "flag18"]))
