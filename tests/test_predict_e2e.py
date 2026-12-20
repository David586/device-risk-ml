import json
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
    assert (
        metadata["final_fit_rows"]
        + metadata["calibration_rows"]
        + metadata["evaluation_rows"]
        + metadata["embargo_rows"]
        == len(train_frame)
    )
    assert not any(name.endswith("_future") or name == "future_event_count" for name in artifact["feature_names"])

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
    assert artifact["metadata"]["final_fit_rows"] == len(train_frame) - artifact["metadata"]["calibration_rows"]
    assert calibration["final_fit"] == "all"
    assert calibration["evaluation_block_used_for_fit_or_calibration"] is True
    assert calibration["calibration_in_sample"] is False
    provenance = training["fit_provenance"]
    assert provenance["final_fit_rows"] == len(train_frame) - artifact["metadata"]["calibration_rows"]
    assert provenance["sources"][0]["final_fit"] == provenance["final_fit_rows"]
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


def _t1_like_snapshot(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Move every device to just after one more event, as the T+1 snapshot does."""
    rng = np.random.default_rng(seed)
    out = frame.drop(columns=["label"], errors="ignore").copy()
    event_cols = [f"data{i}" for i in range(1, 16)]
    for idx, row in out.iterrows():
        free = [c for c in event_cols if row[c] == 0]
        new_time = int(row["data16"]) + int(rng.integers(50, 400))
        out.at[idx, free[0]] = new_time
        out.at[idx, "data16"] = new_time + int(rng.integers(1, 90))
    return out


def test_history_from_test_trains_on_new_devices_without_reading_label(tmp_path, train_frame):
    later = _t1_like_snapshot(train_frame, seed=1)
    new_devices = _t1_like_snapshot(make_snapshot(300, seed=55, include_label=False, id_prefix="fresh"), seed=2)
    test_frame = pd.concat([later, new_devices], ignore_index=True)
    train_csv = tmp_path / "train.csv"
    train_frame.to_csv(train_csv, index=False)

    def train_with(test: pd.DataFrame, tag: str) -> tuple[dict, dict]:
        test_csv = tmp_path / f"test_{tag}.csv"
        test.to_csv(test_csv, index=False)
        model_path = tmp_path / f"model_{tag}.joblib"
        training = run_training(
            str(train_csv), str(model_path), test_path=str(test_csv), history_from_test=True,
            validation_scheme="temporal_data16", seed=5, catboost_iterations=10, catboost_depth=3,
            reports_dir=str(tmp_path / f"reports_{tag}"), run_ablations=False,
        )
        return training, joblib.load(model_path)

    training, artifact = train_with(test_frame.assign(label=0), "zero")
    info = training["history_from_test"]
    assert info["devices"] > 0
    assert info["train_replay_check"]["events_replayed_share"] == 1.0
    # Synthetic train labels do not follow the real rule; only the replay is checked here.
    assert 0.0 <= info["train_replay_check"]["label_rule_agreement"] <= 1.0
    assert training["selection_basis"] == "t1_global_queue"
    for metrics in training["comparison"].values():
        assert metrics["new_device_history_slice"]["n"] > 0
        assert metrics["t1_global_queue"]["n"] > 0
        assert metrics["t1_global_queue"]["n"] == metrics["t1_global_queue"]["queue_composition"]["unique_ids"]
        assert metrics["t1_global_queue"]["queue_composition"]["duplicate_id_rows"] == 0
        assert "recall_at_k" in metrics["t1_global_queue"]["top_k"]["10%"]
        assert metrics["t1_global_queue_row_sample"]["n"] > 0
    assert not {"flag18", "flag19", "add1", "add2"} & set(artifact["feature_names"])
    assert not any(name.endswith("_future") or name == "future_event_count" for name in artifact["feature_names"])
    assert artifact["metadata"]["history_rows"] == info["rows"]
    report = (tmp_path / "reports_zero" / "analysis_results.md").read_text(encoding="utf-8")
    assert "## История новых устройств T+1" in report
    assert "## Общая очередь, похожая на T+1" in report
    assert "очередь уникальных устройств" in report
    assert "### Сравнение с прежней выборкой состояний" in report
    assert training["queue_construction"]["unique_device_queue"]["duplicate_id_rows"] == 0
    assert training["queue_construction"]["state_rule"] == "latest_reconstructed_data16"
    assert "## Происхождение строк финального обучения" in report
    assert "Сравнение покрытых и исключённых новых устройств" in report
    assert info["representativeness"]["covered"]["devices"] == info["coverage"]["history_devices"]
    assert info["representativeness"]["excluded"]["devices"] == info["coverage"]["excluded_devices"]
    assert "## Устойчивость разницы Logistic Regression и CatBoost" in report
    assert "## Альтернативные политики очереди" in report
    assert "Исходное разбиение train:" in report
    assert "Исходные train-строки повторно не используются." in report
    assert "round(N_known * p_new / (1 - p_new))" in report
    audit = info["label_observation_audit"]
    assert audit["ok"] is True
    assert audit["negative_incomplete_horizon"] == 0
    assert audit["rows_without_next_event"] == 0
    provenance = training["fit_provenance"]
    assert provenance["final_fit_rows"] + provenance["excluded_rows"] == provenance["total_rows"]
    assert "t1_global_queue" in training["model_stability"]["slices"]
    assert training["model_stability"]["slices"]["t1_global_queue"]["n_bootstrap"] == 1000
    assert {row["policy"] for row in training["queue_policies"]["logistic_regression"]} == {"global", "group", "hybrid"}

    training_flipped, artifact_flipped = train_with(test_frame.assign(label=1), "one")
    assert artifact_flipped["metadata"]["history_from_test"] == artifact["metadata"]["history_from_test"]
    assert training_flipped["champion"] == training["champion"]
    assert training_flipped["selection_basis"] == training["selection_basis"]
    for name in training["comparison"]:
        assert (
            training_flipped["comparison"][name]["t1_global_queue"]["top_k"]["10%"]["precision_at_k"]
            == training["comparison"][name]["t1_global_queue"]["top_k"]["10%"]["precision_at_k"]
        )
    assert training_flipped["queue_construction"] == training["queue_construction"]
    assert training_flipped["history_from_test"]["representativeness"] == training["history_from_test"]["representativeness"]
    assert artifact["metadata"]["final_calibration"]["calibrator_fit_on_final_model"] is True
    assert artifact["metadata"]["final_calibration"]["metrics_refer_to_fit_block_model"] is True

    test_csv = tmp_path / "test_zero.csv"
    out = tmp_path / "out.csv"
    run_prediction(str(test_csv), str(tmp_path / "model_zero.joblib"), str(out), alert_rate=0.10)
    assert len(pd.read_csv(out)) == len(test_frame)


def test_history_from_test_requires_test_path(tmp_path, train_frame):
    train_csv = tmp_path / "train.csv"
    train_frame.to_csv(train_csv, index=False)
    with pytest.raises(ValueError, match="history_from_test"):
        run_training(str(train_csv), str(tmp_path / "m.joblib"), history_from_test=True)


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
    diagnostics = json.loads(out1.with_suffix(".diagnostics.json").read_text(encoding="utf-8"))
    assert diagnostics["artifact_version"] == 1
    assert diagnostics["calibrator_present"] in {True, False}
    assert "ran_at_utc" in diagnostics
    assert diagnostics["drift_changes_predictions"] is False


def test_predict_rejects_missing_feature_duplicate_ids_and_bad_artifact(tmp_path, train_frame, inference_frame):
    train_csv = tmp_path / "train.csv"
    model_path = tmp_path / "model.joblib"
    train_frame.to_csv(train_csv, index=False)
    run_training(
        str(train_csv), str(model_path), validation_scheme="temporal_data16",
        seed=4, catboost_iterations=8, catboost_depth=3,
        reports_dir=str(tmp_path / "reports"), run_ablations=False,
    )

    missing = inference_frame.drop(columns=["data1"])
    missing_csv = tmp_path / "missing.csv"
    missing.to_csv(missing_csv, index=False)
    with pytest.raises(Exception, match="Missing required|missing"):
        run_prediction(str(missing_csv), str(model_path), str(tmp_path / "missing_out.csv"))

    duplicated = pd.concat([inference_frame, inference_frame.iloc[[0]]], ignore_index=True)
    dup_csv = tmp_path / "dup.csv"
    duplicated.to_csv(dup_csv, index=False)
    with pytest.raises(Exception, match="unique"):
        run_prediction(str(dup_csv), str(model_path), str(tmp_path / "dup_out.csv"))

    empty = inference_frame.iloc[0:0]
    empty_csv = tmp_path / "empty.csv"
    empty.to_csv(empty_csv, index=False)
    with pytest.raises(Exception, match="empty"):
        run_prediction(str(empty_csv), str(model_path), str(tmp_path / "empty_out.csv"))

    broken = joblib.load(model_path)
    broken.pop("feature_names")
    bad_model = tmp_path / "bad.joblib"
    joblib.dump(broken, bad_model)
    test_csv = tmp_path / "test.csv"
    inference_frame.to_csv(test_csv, index=False)
    with pytest.raises(ValueError, match="missing required keys"):
        run_prediction(str(test_csv), str(bad_model), str(tmp_path / "bad_out.csv"))


def test_predict_works_without_label_and_without_calibrator(tmp_path, train_frame, inference_frame):
    train_csv = tmp_path / "train.csv"
    model_path = tmp_path / "model.joblib"
    train_frame.to_csv(train_csv, index=False)
    run_training(
        str(train_csv), str(model_path), validation_scheme="temporal_data16",
        seed=6, catboost_iterations=8, catboost_depth=3,
        reports_dir=str(tmp_path / "reports"), run_ablations=False,
    )
    artifact = joblib.load(model_path)
    artifact["calibrator"] = None
    joblib.dump(artifact, model_path)

    no_label = inference_frame.drop(columns=["label"])
    test_csv = tmp_path / "nolabel.csv"
    no_label.to_csv(test_csv, index=False)
    extra = no_label.copy()
    extra["unused_column"] = 1
    extra_csv = tmp_path / "extra.csv"
    extra.to_csv(extra_csv, index=False)

    out = tmp_path / "out.csv"
    result = run_prediction(str(test_csv), str(model_path), str(out), top_k=7)
    predictions = pd.read_csv(out)
    assert result["calibrator_present"] is False
    assert int(predictions["alert"].sum()) == 7
    assert list(predictions["risk_rank"]) == list(range(1, len(predictions) + 1))
    run_prediction(str(extra_csv), str(model_path), str(tmp_path / "extra_out.csv"), top_k=7)
    pd.testing.assert_frame_equal(pd.read_csv(out), pd.read_csv(tmp_path / "extra_out.csv"))
