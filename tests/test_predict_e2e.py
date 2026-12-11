import numpy as np
import pandas as pd
import joblib

from device_risk.predict import run_prediction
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
