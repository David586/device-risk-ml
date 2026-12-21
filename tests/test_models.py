import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning

from device_risk.features import build_features
from device_risk.models import (
    DeviceAgeRanker,
    apply_calibrator,
    fit_model,
    fit_monotonic_calibrator,
    make_candidate,
    predict_raw_probability,
    prepare_catboost_frame,
)


def _heavy_tail_frame(train_frame):
    frame = train_frame.copy()
    rng = np.random.default_rng(0)
    frame["add1"] = np.where(rng.random(len(frame)) < 0.6, 0.0, rng.lognormal(10, 3, len(frame)))
    return frame


def test_age_rule_keeps_order_beyond_training_range():
    fit_X = pd.DataFrame({"device_age": [1000.0, 2000.0, 3000.0]})
    model = DeviceAgeRanker().fit(fit_X, np.array([0, 1, 0]))
    ages = np.array([500.0, 1500.0, 3000.0, 3001.0, 5000.0, 9000.0])
    score = model.predict_proba(pd.DataFrame({"device_age": ages}))[:, 1]
    assert np.all(np.diff(score) > 0)
    assert np.all((score > 0) & (score < 1))


def test_age_rule_handles_missing_constant_and_extreme_ages():
    model = DeviceAgeRanker().fit(pd.DataFrame({"device_age": [10.0, 10.0, 10.0]}), np.array([0, 1, 0]))
    scores = predict_raw_probability(model, pd.DataFrame({"device_age": [10.0, np.nan, 1e12, -1e12]}))
    assert np.isfinite(scores).all()
    assert scores[1] == pytest.approx(scores[0])
    constant = predict_raw_probability(model, pd.DataFrame({"device_age": [10.0, 10.0]}))
    assert constant[0] == pytest.approx(constant[1])


def test_logistic_baseline_converges_and_is_deterministic(train_frame):
    frame = _heavy_tail_frame(train_frame)
    X = build_features(frame)
    y = frame["label"].to_numpy()
    scores = []
    for _ in range(2):
        model = make_candidate("logistic_regression", X, seed=42)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            fit_model(model, "logistic_regression", X, y)
        scores.append(predict_raw_probability(model, X))
    np.testing.assert_array_equal(scores[0], scores[1])


def test_fit_model_rejects_single_class_and_invalid_labels(train_frame):
    X = build_features(train_frame)
    model = make_candidate("logistic_regression", X, seed=1)
    with pytest.raises(ValueError, match="both classes"):
        fit_model(model, "logistic_regression", X, np.zeros(len(X), dtype=int))
    with pytest.raises(ValueError, match="0 and 1"):
        fit_model(model, "logistic_regression", X, np.full(len(X), 0.5))
    with pytest.raises(ValueError, match="NaN"):
        bad = train_frame["label"].to_numpy(dtype=float)
        bad[0] = np.nan
        fit_model(model, "logistic_regression", X, bad)
    with pytest.raises(ValueError, match="different lengths"):
        fit_model(model, "logistic_regression", X, np.array([0, 1]))
    with pytest.raises(ValueError, match="empty"):
        fit_model(model, "logistic_regression", X.iloc[0:0], np.array([], dtype=int))


def test_predict_raw_probability_uses_positive_class_index():
    class Reversed:
        classes_ = np.array([1, 0])

        def predict_proba(self, X):
            n = len(X)
            return np.column_stack([np.full(n, 0.8), np.full(n, 0.2)])

    scores = predict_raw_probability(Reversed(), pd.DataFrame({"x": [1, 2, 3]}))
    np.testing.assert_allclose(scores, 0.8)


def test_predict_raw_probability_rejects_single_class_model():
    model = DummyClassifier(strategy="prior")
    model.fit(np.zeros((4, 1)), np.array([1, 1, 1, 1]))
    with pytest.raises(ValueError, match="single class"):
        predict_raw_probability(model, pd.DataFrame({"x": [1, 2]}))


def test_models_accept_numeric_and_categorical_missing_values(train_frame):
    frame = train_frame.copy()
    frame.loc[0, "add1"] = np.nan
    frame.loc[1, "flag1"] = np.nan
    X = build_features(frame)
    y = frame["label"].to_numpy()
    for name in ("logistic_regression", "catboost"):
        model = make_candidate(name, X, seed=2, catboost_iterations=8, catboost_depth=3)
        fit_model(model, name, X, y)
        scores = predict_raw_probability(model, X)
        assert scores.shape == (len(X),)
        assert np.isfinite(scores).all()


def test_unknown_categories_do_not_break_scoring(train_frame):
    X = build_features(train_frame)
    y = train_frame["label"].to_numpy()
    model = make_candidate("logistic_regression", X, seed=3)
    fit_model(model, "logistic_regression", X, y)
    mutated = X.copy()
    mutated["flag1"] = "unseen-category"
    scores = predict_raw_probability(model, mutated)
    assert np.isfinite(scores).all()


def test_catboost_missing_category_token_is_stable():
    frame = pd.DataFrame({"flag1": ["1", None, np.nan], "device_age": [1.0, 2.0, 3.0]})
    prepared, cat_cols = prepare_catboost_frame(frame)
    assert cat_cols == ["flag1"]
    assert prepared["flag1"].tolist() == ["1", "__MISSING__", "__MISSING__"]


def test_calibration_rejects_invalid_inputs():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    calibrator = fit_monotonic_calibrator(scores, labels)
    assert calibrator is not None
    calibrated = apply_calibrator(calibrator, scores)
    assert calibrated.shape == scores.shape
    with pytest.raises(ValueError, match="empty"):
        fit_monotonic_calibrator(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="both classes"):
        fit_monotonic_calibrator(scores, np.array([1, 1, 1, 1]))
    with pytest.raises(ValueError, match="equal length"):
        fit_monotonic_calibrator(scores, np.array([0, 1]))
    with pytest.raises(ValueError, match="NaN"):
        fit_monotonic_calibrator(np.array([0.1, np.nan, 0.8]), np.array([0, 1, 1]))
    with pytest.raises(ValueError, match="0 and 1"):
        fit_monotonic_calibrator(scores, np.array([0.0, 0.2, 1.0, 1.0]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fit_monotonic_calibrator(np.array([0.1, 0.2, 1.2]), np.array([0, 1, 1]))


def test_constant_scores_skip_calibration_and_missing_calibrator_clips():
    scores = np.array([0.4, 0.4, 0.4, 0.4])
    labels = np.array([0, 1, 0, 1])
    assert fit_monotonic_calibrator(scores, labels) is None
    clipped = apply_calibrator(None, np.array([-0.2, 0.3, 1.4]))
    np.testing.assert_allclose(clipped, [0.0, 0.3, 1.0])
