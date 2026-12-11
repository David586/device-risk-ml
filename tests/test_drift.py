from device_risk.drift import build_drift_reference, diagnose_inference_drift


def test_drift_reference_matches_same_snapshot(train_frame):
    reference = build_drift_reference(train_frame)
    result = diagnose_inference_drift(train_frame.drop(columns=["label"]), reference, set(train_frame["id"].astype(str)))
    assert result["new_devices"]["new_count"] == 0
    assert result["unknown_categories"]["flag18"]["unknown_count"] == 0
    assert result["numeric_psi"]["snapshot_reference"]["psi"] < 1e-6
    assert result["numeric_psi"]["data16"]["psi"] < 1e-6


def test_drift_flags_recency_collapse_that_raw_columns_miss(train_frame):
    reference = build_drift_reference(train_frame)
    shifted = train_frame.drop(columns=["label"]).copy()
    events = [f"data{i}" for i in range(1, 16)]
    # Keep data16, data17, data18 and event presence; only move events next to data16.
    for col in events:
        present = shifted[col] > 0
        shifted.loc[present, col] = shifted.loc[present, "data16"] - 1
    result = diagnose_inference_drift(shifted, reference)
    assert result["numeric_psi"]["data16"]["psi"] < 1e-6
    assert result["numeric_psi"]["last_event_delta"]["status"] == "warning"
    assert result["overall_status"] == "warning"


def test_drift_reports_share_outside_training_range(train_frame):
    reference = build_drift_reference(train_frame)
    older = train_frame.drop(columns=["label"]).copy()
    age_max = (train_frame["data16"] - train_frame["data18"]).max()
    older.loc[:9, "data18"] = older.loc[:9, "data16"] - age_max - 100
    result = diagnose_inference_drift(older, reference)
    assert result["numeric_psi"]["device_age"]["above_train_max_share"] == 10 / len(older)


def test_drift_detects_new_category_and_device(train_frame, inference_frame):
    reference = build_drift_reference(train_frame)
    result = diagnose_inference_drift(inference_frame.drop(columns=["label"]), reference, set(train_frame["id"].astype(str)))
    assert result["new_devices"]["new_count"] == len(inference_frame)
    assert result["unknown_categories"]["flag18"]["unknown_count"] == len(inference_frame)
