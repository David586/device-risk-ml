from device_risk.drift import build_drift_reference, diagnose_inference_drift


def test_drift_reference_matches_same_snapshot(train_frame):
    reference = build_drift_reference(train_frame)
    result = diagnose_inference_drift(train_frame.drop(columns=["label"]), reference, set(train_frame["id"].astype(str)))
    assert result["new_devices"]["new_count"] == 0
    assert result["unknown_categories"]["flag18"]["unknown_count"] == 0
    assert result["numeric_psi"]["snapshot_reference"]["psi"] < 1e-6
    assert result["numeric_psi"]["data16"]["psi"] < 1e-6


def test_drift_detects_new_category_and_device(train_frame, inference_frame):
    reference = build_drift_reference(train_frame)
    result = diagnose_inference_drift(inference_frame.drop(columns=["label"]), reference, set(train_frame["id"].astype(str)))
    assert result["new_devices"]["new_count"] == len(inference_frame)
    assert result["unknown_categories"]["flag18"]["unknown_count"] == len(inference_frame)
