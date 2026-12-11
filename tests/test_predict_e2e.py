import logging

import numpy as np
import pandas as pd
import joblib
import pytest

from device_risk.features import build_features
from device_risk.predict import run_prediction
from device_risk.splitting import temporal_three_way_split
from device_risk.train import run_training
from conftest import make_snapshot


def test_train_predict_end_to_end_and_new_categories(tmp_path, train_frame, inference_frame):
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    model_path = tmp_path / "model.joblib"
    output_path = tmp_path / "predictions.csv"
    train_frame.to_csv(train_csv, index=False)
    inference_frame.to_csv(test_csv, index=False)

    training = run_training(
        str(train_csv), str(model_path),
        validation_scheme="temporal_data16", seed=7,
        catboost_iterations=25, catboost_depth=4,
        reports_dir=str(tmp_path / "reports"),
    )
    assert training["champion"] in {"dummy_prior", "device_age_rule", "logistic_regression", "catboost"}
    assert model_path.exists()
    assert set(training["comparison"]) == {"dummy_prior", "device_age_rule", "logistic_regression", "catboost"}
    assert {row["experiment"] for row in training["feature_ablation"]} == {
        "catboost_with_absolute_time", "catboost_without_device_age", "catboost_without_add1",
    }
    assert (tmp_path / "reports" / "feature_ablation.csv").exists()
    artifact = joblib.load(model_path)
    metadata = artifact["metadata"]
    assert metadata["final_calibration"]["evaluation_block_used_for_fit_or_calibration"] is False
    assert metadata["final_fit_rows"] + metadata["calibration_rows"] + metadata["evaluation_rows"] == len(train_frame)

    result = run_prediction(str(test_csv), str(model_path), str(output_path), alert_rate=0.10)
    predictions = pd.read_csv(output_path)
    assert len(predictions) == len(inference_frame)
    assert set(predictions.columns) == {"id", "risk_score", "risk_rank", "alert"}
    assert predictions["risk_score"].between(0, 1).all()
    assert sorted(predictions["risk_rank"].tolist()) == list(range(1, len(predictions) + 1))
    assert int(predictions["alert"].sum()) == int(np.floor(len(predictions) * 0.10))
    assert result["drift"]["new_devices"]["new_count"] == len(inference_frame)
    assert result["drift"]["unknown_categories"]["flag18"]["unknown_count"] == len(inference_frame)


def test_predict_logs_new_devices_and_unknown_categories(tmp_path, train_frame, inference_frame, caplog):
    train_csv, test_csv = tmp_path / "train.csv", tmp_path / "test.csv"
    model_path = tmp_path / "model.joblib"
    train_frame.to_csv(train_csv, index=False)
    inference_frame.to_csv(test_csv, index=False)
    run_training(
        str(train_csv), str(model_path), validation_scheme="temporal_data16",
        seed=3, catboost_iterations=10, catboost_depth=3,
        reports_dir=str(tmp_path / "reports"), run_ablations=False,
    )
    with caplog.at_level(logging.WARNING, logger="device_risk.predict"):
        run_prediction(str(test_csv), str(model_path), str(tmp_path / "out.csv"), top_k=5)
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(f"{len(inference_frame)} devices (100.00%) were not present" in m for m in messages)
    assert any(m.startswith(f"flag18: {len(inference_frame)} rows") for m in messages)


def test_training_reports_t1_support_slice(tmp_path, train_frame, inference_frame):
    test_frame = inference_frame.copy()
    test_frame["data1"] = test_frame["data16"] - 300
    train_csv, test_csv = tmp_path / "train.csv", tmp_path / "test.csv"
    train_frame.to_csv(train_csv, index=False)
    test_frame.to_csv(test_csv, index=False)
    training = run_training(
        str(train_csv), str(tmp_path / "model.joblib"), test_path=str(test_csv),
        validation_scheme="temporal_data16", seed=5, catboost_iterations=10, catboost_depth=3,
        reports_dir=str(tmp_path / "reports"), run_ablations=False,
    )
    X_train = build_features(train_frame)
    cap = build_features(test_frame)["last_event_delta"].max()
    assert cap <= 300
    eval_mask = temporal_three_way_split(train_frame)["evaluation"]
    expected = int((eval_mask & X_train["last_event_delta"].le(cap).to_numpy()).sum())
    assert 0 < expected < int(eval_mask.sum())
    for name, metrics in training["comparison"].items():
        assert metrics["t1_support_slice"]["n"] == expected, name
    report = (tmp_path / "reports" / "analysis_results.md").read_text(encoding="utf-8")
    assert "## Срез, похожий на T+1" in report


def test_final_fit_all_uses_every_training_row(tmp_path, train_frame, inference_frame):
    train_csv, test_csv = tmp_path / "train.csv", tmp_path / "test.csv"
    model_path = tmp_path / "model.joblib"
    train_frame.to_csv(train_csv, index=False)
    inference_frame.to_csv(test_csv, index=False)
    training = run_training(
        str(train_csv), str(model_path), validation_scheme="temporal_data16",
        seed=11, catboost_iterations=10, catboost_depth=3,
        reports_dir=str(tmp_path / "reports"), run_ablations=False, final_fit="all",
    )
    artifact = joblib.load(model_path)
    calibration = artifact["metadata"]["final_calibration"]
    assert artifact["metadata"]["final_fit_rows"] == len(train_frame)
    assert calibration["final_fit"] == "all"
    assert calibration["evaluation_block_used_for_fit_or_calibration"] is True
    assert calibration["calibration_in_sample"] is (training["champion"] != "dummy_prior")
    run_prediction(str(test_csv), str(model_path), str(tmp_path / "out.csv"), alert_rate=0.10)
    assert len(pd.read_csv(tmp_path / "out.csv")) == len(inference_frame)


def test_unknown_final_fit_rejected(tmp_path, train_frame):
    train_csv = tmp_path / "train.csv"
    train_frame.to_csv(train_csv, index=False)
    with pytest.raises(ValueError, match="final_fit"):
        run_training(str(train_csv), str(tmp_path / "m.joblib"), final_fit="everything")


def test_training_without_test_has_no_support_slice(tmp_path, train_frame):
    train_csv = tmp_path / "train.csv"
    train_frame.to_csv(train_csv, index=False)
    training = run_training(
        str(train_csv), str(tmp_path / "model.joblib"), validation_scheme="temporal_data16",
        seed=5, catboost_iterations=10, catboost_depth=3,
        reports_dir=str(tmp_path / "reports"), run_ablations=False,
    )
    assert all("t1_support_slice" not in m for m in training["comparison"].values())


def test_test_label_does_not_change_predictions(tmp_path, train_frame, inference_frame):
    train_csv = tmp_path / "train.csv"
    model_path = tmp_path / "model.joblib"
    train_frame.to_csv(train_csv, index=False)
    run_training(
        str(train_csv), str(model_path), validation_scheme="temporal_data16",
        seed=13, catboost_iterations=20, catboost_depth=4,
        reports_dir=str(tmp_path / "reports"),
    )

    first = inference_frame.copy()
    second = inference_frame.copy()
    first["label"] = 0
    second["label"] = 1
    first_csv, second_csv = tmp_path / "first.csv", tmp_path / "second.csv"
    first.to_csv(first_csv, index=False)
    second.to_csv(second_csv, index=False)

    out1, out2 = tmp_path / "out1.csv", tmp_path / "out2.csv"
    run_prediction(str(first_csv), str(model_path), str(out1), alert_rate=0.1)
    run_prediction(str(second_csv), str(model_path), str(out2), alert_rate=0.1)
    a, b = pd.read_csv(out1), pd.read_csv(out2)
    pd.testing.assert_frame_equal(a, b)
