import pandas as pd
import pytest

from device_risk.io import read_snapshot_csv
from device_risk.validation import SchemaError, validate_snapshot
from conftest import make_snapshot


def test_predict_drops_label_and_reports_presence(train_frame):
    checked, diagnostics = validate_snapshot(train_frame, role="predict")
    assert "label" not in checked.columns
    assert diagnostics.label_was_present is True


def test_predict_csv_reader_excludes_label_at_read_time(tmp_path, train_frame):
    path = tmp_path / "test.csv"
    frame = train_frame.copy()
    frame["label"] = "DO_NOT_READ_TARGET"
    frame.to_csv(path, index=False)
    loaded = read_snapshot_csv(path, role="predict")
    assert "label" not in loaded.columns


def test_duplicate_ids_rejected(train_frame):
    broken = pd.concat([train_frame, train_frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(SchemaError, match="unique"):
        validate_snapshot(broken, role="train")


def test_missing_required_column_rejected(train_frame):
    with pytest.raises(SchemaError, match="Missing required"):
        validate_snapshot(train_frame.drop(columns="data1"), role="train")


def test_non_integer_category_rejected(train_frame):
    broken = train_frame.copy()
    broken["flag1"] = broken["flag1"].astype(float)
    broken.loc[0, "flag1"] = 1.25
    with pytest.raises(SchemaError, match="non-integer"):
        validate_snapshot(broken, role="train")


def test_large_share_of_negative_device_age_rejected(train_frame):
    broken = train_frame.copy()
    broken["data16"] = broken["data18"] - 100
    with pytest.raises(SchemaError, match="data16 < data18"):
        validate_snapshot(broken, role="train")


def test_event_at_or_after_snapshot_is_counted(train_frame):
    broken = train_frame.copy()
    broken.loc[0, "data1"] = broken.loc[0, "data16"]
    _, diagnostics = validate_snapshot(broken, role="train")
    assert diagnostics.future_event_rows >= 1


def test_infinity_rejected(train_frame):
    broken = train_frame.copy()
    broken.loc[0, "add1"] = float("inf")
    with pytest.raises(SchemaError, match="inf"):
        validate_snapshot(broken, role="train")
