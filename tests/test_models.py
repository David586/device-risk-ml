import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from device_risk.features import build_features
from device_risk.models import DeviceAgeRanker, fit_model, make_candidate, predict_raw_probability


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
