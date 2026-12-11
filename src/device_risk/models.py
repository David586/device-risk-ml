"""Candidate model factories and probability calibration."""
from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class DeviceAgeRanker:
    """Rank by device age. Higher age means higher score.

    The score is a logistic function of device_age standardized on the
    training rows, so it stays strictly increasing outside the training
    range: on later snapshots many devices are older than any fit row, and a
    clipped score would leave their order to the id tie-break. Isotonic
    calibration, when it is fit later, turns that rank into a probability
    without changing the order.
    """

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "DeviceAgeRanker":
        del y
        age = pd.to_numeric(X["device_age"], errors="coerce").to_numpy(dtype=float)
        finite = age[np.isfinite(age)]
        if finite.size == 0:
            raise ValueError("device_age has no finite values")
        self.min_age_ = float(finite.min())
        self.mean_age_ = float(finite.mean())
        self.scale_age_ = max(float(finite.std()), 1.0)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        age = pd.to_numeric(X["device_age"], errors="coerce").to_numpy(dtype=float)
        filled = np.where(np.isfinite(age), age, self.min_age_)
        score = 1.0 / (1.0 + np.exp(-(filled - self.mean_age_) / self.scale_age_))
        return np.column_stack([1.0 - score, score])


def make_candidate(
    name: str,
    X: pd.DataFrame,
    *,
    seed: int = 42,
    catboost_iterations: int = 200,
    catboost_depth: int = 6,
    catboost_verbose: int = 0,
):
    cat_cols = list(X.select_dtypes(include=["object", "category", "string"]).columns)
    num_cols = [c for c in X.columns if c not in cat_cols]

    if name == "dummy_prior":
        return DummyClassifier(strategy="prior")
    if name == "device_age_rule":
        return DeviceAgeRanker()
    if name == "logistic_regression":
        # add1 is zero in most rows, so its IQR is 0 and RobustScaler would leave
        # values in the millions; liblinear then stopped before convergence and
        # gave run-to-run different scores. StandardScaler + lbfgs converges
        # and is deterministic.
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ])
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            # flag18 has thousands of levels. The linear baseline keeps the
            # frequent ones; CatBoost sees the full category set.
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20, max_categories=40)),
        ])
        preprocessor = ColumnTransformer([
            ("numeric", numeric_pipe, num_cols),
            ("categorical", categorical_pipe, cat_cols),
        ], remainder="drop")
        return Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(C=0.1, max_iter=2000, solver="lbfgs", random_state=seed)),
        ])
    if name == "catboost":
        return CatBoostClassifier(
            iterations=int(catboost_iterations),
            depth=int(catboost_depth),
            learning_rate=0.05,
            loss_function="Logloss",
            eval_metric="PRAUC",
            l2_leaf_reg=5.0,
            random_seed=int(seed),
            verbose=int(catboost_verbose) if catboost_verbose else False,
            allow_writing_files=False,
            thread_count=-1,
            auto_class_weights=None,
        )
    raise ValueError(f"Unknown model: {name}")


def fit_model(model, name: str, X: pd.DataFrame, y: np.ndarray) -> None:
    if name == "catboost":
        cat_cols = list(X.select_dtypes(include=["object", "category", "string"]).columns)
        model.fit(X, y, cat_features=cat_cols)
    elif name == "dummy_prior":
        model.fit(np.zeros((len(y), 1), dtype=float), y)
    else:
        model.fit(X, y)


def predict_raw_probability(model, X: pd.DataFrame) -> np.ndarray:
    if isinstance(model, DummyClassifier):
        model_input = np.zeros((len(X), 1), dtype=float)
    else:
        model_input = X
    probability = np.asarray(model.predict_proba(model_input), dtype=float)[:, 1]
    return np.clip(probability, 1e-8, 1 - 1e-8)


def fit_monotonic_calibrator(raw_scores: np.ndarray, y_calibration: np.ndarray):
    """Fit monotonic isotonic calibration on a chronological calibration block."""
    raw_scores = np.asarray(raw_scores, dtype=float)
    y_calibration = np.asarray(y_calibration, dtype=int)
    if np.unique(y_calibration).size < 2:
        raise ValueError("Calibration block must contain both classes")
    if np.unique(raw_scores).size < 3:
        return None
    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    calibrator.fit(raw_scores, y_calibration)
    return calibrator


def apply_calibrator(calibrator, raw_scores: np.ndarray) -> np.ndarray:
    raw_scores = np.asarray(raw_scores, dtype=float)
    if calibrator is None:
        return np.clip(raw_scores, 0.0, 1.0)
    return np.clip(np.asarray(calibrator.predict(raw_scores), dtype=float), 0.0, 1.0)
