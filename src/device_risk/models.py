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

from .features import MISSING_CATEGORY

POSITIVE_CLASS = 1


def as_binary_labels(values, *, name: str = "labels") -> np.ndarray:
    """Return 0/1 labels without silently rounding fractional values."""
    array = np.asarray(values)
    if array.size == 0:
        raise ValueError(f"{name} is empty")
    if array.dtype == bool:
        return array.astype(int)
    numeric = pd.to_numeric(pd.Series(array.reshape(-1)), errors="coerce").to_numpy(dtype=float)
    if numeric.size != array.size:
        raise ValueError(f"{name} must be a one-dimensional binary vector")
    if not np.isfinite(numeric).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    if not np.isin(numeric, (0.0, 1.0)).all():
        raise ValueError(f"{name} must contain only 0 and 1")
    return numeric.astype(int)


def validate_training_target(X, y) -> np.ndarray:
    """Check that a training matrix and target can support binary ranking."""
    if X is None or y is None:
        raise ValueError("Training features and labels are required")
    n_rows = len(X)
    labels = as_binary_labels(y, name="y")
    if n_rows == 0:
        raise ValueError("Training sample is empty")
    if labels.size != n_rows:
        raise ValueError(f"X and y have different lengths: {n_rows} != {labels.size}")
    if np.unique(labels).size < 2:
        raise ValueError("Training labels must contain both classes 0 and 1")
    return labels


def categorical_feature_columns(X: pd.DataFrame) -> list[str]:
    return list(X.select_dtypes(include=["object", "category", "string"]).columns)


def prepare_catboost_frame(
    X: pd.DataFrame,
    cat_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Normalize categorical columns to strings and a single missing token."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("CatBoost features must be a pandas DataFrame")
    frame = X.copy()
    columns = categorical_feature_columns(frame) if cat_cols is None else list(cat_cols)
    missing = [col for col in columns if col not in frame.columns]
    if missing:
        raise ValueError(f"Categorical columns missing from feature matrix: {missing}")
    for col in columns:
        values = frame[col]
        missing = values.isna()
        as_string = values.astype("string")
        frame[col] = as_string.mask(missing, MISSING_CATEGORY).astype("object")
    return frame, columns


def _stable_sigmoid(values: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function. Extreme inputs saturate at 0 or 1."""
    z = np.asarray(values, dtype=float)
    out = np.empty_like(z, dtype=float)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


class DeviceAgeRanker:
    """Rank by device age. Higher age means higher score.

    The score is a logistic function of device_age standardized on the
    training rows, so it stays increasing outside the training range: on later
    snapshots many devices are older than any fit row, and a clipped score
    would leave their order to the id tie-break. Isotonic calibration, when it
    is fit later, turns that rank into a probability-like score without
    changing the order.

    Floating-point scores are not guaranteed to stay strictly distinct for
    every extreme age: once the logistic saturates, several devices can share
    0 or 1 and the ranking then falls back to the deterministic id tie-break.
    Missing ages are filled with the training minimum.
    """

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "DeviceAgeRanker":
        del y
        if "device_age" not in X.columns:
            raise ValueError("device_age is required")
        if len(X) == 0:
            raise ValueError("Training sample is empty")
        age = pd.to_numeric(X["device_age"], errors="coerce").to_numpy(dtype=float)
        finite = age[np.isfinite(age)]
        if finite.size == 0:
            raise ValueError("device_age has no finite values")
        self.min_age_ = float(finite.min())
        self.mean_age_ = float(finite.mean())
        self.scale_age_ = max(float(finite.std()), 1.0)
        self.classes_ = np.array([0, 1], dtype=int)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "mean_age_"):
            raise ValueError("DeviceAgeRanker must be fit before predict_proba")
        if "device_age" not in X.columns:
            raise ValueError("device_age is required")
        age = pd.to_numeric(X["device_age"], errors="coerce").to_numpy(dtype=float)
        filled = np.where(np.isfinite(age), age, self.min_age_)
        score = _stable_sigmoid((filled - self.mean_age_) / self.scale_age_)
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
    cat_cols = categorical_feature_columns(X)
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
            ("imputer", SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)),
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
    labels = validate_training_target(X, y)
    if name == "catboost":
        frame, cat_cols = prepare_catboost_frame(X)
        model.fit(frame, labels, cat_features=cat_cols)
    elif name == "dummy_prior":
        model.fit(np.zeros((len(labels), 1), dtype=float), labels)
    else:
        model.fit(X, labels)


def _positive_class_index(model, probability: np.ndarray) -> int:
    if probability.ndim != 2:
        raise ValueError(f"predict_proba must return a 2-d array, got shape {probability.shape}")
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "named_steps"):
        classes = getattr(model.named_steps.get("classifier"), "classes_", None)
    if classes is None:
        if probability.shape[1] != 2:
            raise ValueError(
                "Model does not expose classes_ and predict_proba did not return two columns"
            )
        return 1
    classes = np.asarray(classes)
    if classes.size < 2 or probability.shape[1] < 2:
        raise ValueError("Model was fit on a single class; positive-class probability is undefined")
    if probability.shape[1] != classes.size:
        raise ValueError(
            f"predict_proba columns ({probability.shape[1]}) do not match classes_ ({classes.size})"
        )
    matches = np.flatnonzero(classes == POSITIVE_CLASS)
    if matches.size != 1:
        matches = np.flatnonzero(np.asarray(classes, dtype=float) == float(POSITIVE_CLASS))
    if matches.size != 1:
        raise ValueError(f"Positive class {POSITIVE_CLASS} is missing from classes_={classes.tolist()}")
    return int(matches[0])


def predict_raw_probability(model, X: pd.DataFrame) -> np.ndarray:
    if len(X) == 0:
        return np.asarray([], dtype=float)
    if isinstance(model, DummyClassifier):
        model_input = np.zeros((len(X), 1), dtype=float)
    elif isinstance(model, CatBoostClassifier):
        model_input, _ = prepare_catboost_frame(X)
    else:
        model_input = X
    probability = np.asarray(model.predict_proba(model_input), dtype=float)
    if probability.shape[0] != len(X):
        raise ValueError("predict_proba row count does not match the input sample")
    positive = probability[:, _positive_class_index(model, probability)]
    if not np.isfinite(positive).all():
        raise ValueError("Model returned non-finite positive-class probabilities")
    return np.clip(positive, 1e-8, 1 - 1e-8)


def _as_finite_scores(values, *, name: str) -> np.ndarray:
    scores = np.asarray(values, dtype=float).reshape(-1)
    if scores.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.isfinite(scores).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return scores


def fit_monotonic_calibrator(raw_scores: np.ndarray, y_calibration: np.ndarray):
    """Fit monotonic isotonic calibration on a chronological calibration block.

    Returns None when the raw scores have fewer than three distinct values:
    isotonic regression cannot estimate a useful map from a constant or
    two-point score. Callers must keep ranking on the raw score in that case.
    """
    scores = _as_finite_scores(raw_scores, name="raw_scores")
    labels = as_binary_labels(y_calibration, name="y_calibration")
    if scores.size != labels.size:
        raise ValueError("raw_scores and y_calibration must have equal length")
    if np.any((scores < 0.0) | (scores > 1.0)):
        raise ValueError("Calibration scores must lie in [0, 1]")
    if np.unique(labels).size < 2:
        raise ValueError("Calibration block must contain both classes")
    if np.unique(scores).size < 3:
        return None
    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    calibrator.fit(scores, labels)
    return calibrator


def apply_calibrator(calibrator, raw_scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(raw_scores, dtype=float).reshape(-1)
    if scores.size == 0:
        return scores
    if not np.isfinite(scores).all():
        raise ValueError("raw_scores contains NaN or infinite values")
    if calibrator is None:
        return np.clip(scores, 0.0, 1.0)
    calibrated = np.asarray(calibrator.predict(scores), dtype=float)
    if calibrated.size != scores.size:
        raise ValueError("Calibrator returned a different number of scores")
    if not np.isfinite(calibrated).all():
        raise ValueError("Calibrator returned non-finite values")
    return np.clip(calibrated, 0.0, 1.0)
