"""Lightweight train-reference drift and snapshot-overlap diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import build_features
from .schema import FLAG_COLS, ID_COL, SNAPSHOT_TIME_COL

NUMERIC_DRIFT_COLS = ["data16", "data17", "data18", "add1", "add2"]
# Engineered features with the largest CatBoost importance. Raw columns alone
# miss the T -> T+1 collapse of event recency into a narrow range.
MODEL_FEATURE_DRIFT_COLS = ["device_age", "last_event_delta", "data1_delta", "event_count", "past_event_count"]
PSI_WATCH = 0.10
PSI_WARNING = 0.25


def _numeric_reference(values: pd.Series, bins: int = 10) -> dict:
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return {"edges": [-np.inf, np.inf], "freq": [1.0], "missing_rate": 1.0}
    edges = np.unique(np.quantile(finite, np.linspace(0, 1, bins + 1))).astype(float)
    if len(edges) == 1:
        edges = np.array([edges[0] - 0.5, edges[0] + 0.5])
    # Keep both tails as explicit bins so out-of-range drift is observable.
    counts, _ = np.histogram(finite, bins=np.r_[-np.inf, edges, np.inf])
    freq = (counts + 1e-6) / (counts.sum() + 1e-6 * len(counts))
    return {
        "edges": [float(v) for v in edges],
        "freq": freq.tolist(),
        "missing_rate": float(1.0 - finite.size / max(len(x), 1)),
    }


def _category_token(value: object) -> str:
    if pd.isna(value):
        return "__MISSING__"
    try:
        number = float(value)
        if np.isfinite(number) and number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return str(value)


def _category_reference(values: pd.Series) -> dict:
    x = values.map(_category_token)
    counts = x.value_counts(normalize=True, dropna=False)
    return {"categories": [str(v) for v in counts.index.tolist()], "top_frequency": {str(k): float(v) for k, v in counts.head(100).items()}}


def build_drift_reference(train_df: pd.DataFrame) -> dict:
    X = build_features(train_df)
    numeric = {col: _numeric_reference(train_df[col]) for col in NUMERIC_DRIFT_COLS}
    # Clocks stay in the drift monitor even though they are not model features.
    numeric["snapshot_reference"] = _numeric_reference(
        train_df["data16"].astype(float) + train_df["data17"].astype(float)
    )
    for col in MODEL_FEATURE_DRIFT_COLS:
        numeric[col] = _numeric_reference(X[col])
    categorical = {col: _category_reference(train_df[col]) for col in FLAG_COLS}
    return {"numeric": numeric, "categorical": categorical}


def _psi(reference_freq: list[float], current_counts: np.ndarray) -> float:
    ref = np.asarray(reference_freq, dtype=float)
    cur = np.asarray(current_counts, dtype=float)
    cur = (cur + 1e-6) / (cur.sum() + 1e-6 * len(cur))
    ref = np.clip(ref, 1e-6, 1)
    cur = np.clip(cur, 1e-6, 1)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def _numeric_psi(values: pd.Series, profile: dict) -> float:
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    edges = np.asarray(profile["edges"], dtype=float)
    counts, _ = np.histogram(x[np.isfinite(x)], bins=np.r_[-np.inf, edges, np.inf])
    # Missingness is evaluated as a separate final bucket.
    ref = np.asarray(profile["freq"], dtype=float)
    ref_missing = float(profile.get("missing_rate", 0.0))
    ref = np.r_[ref * (1.0 - ref_missing), ref_missing]
    cur_missing = float((~np.isfinite(x)).mean())
    cur = np.r_[counts.astype(float), cur_missing * len(x)]
    return _psi(ref.tolist(), cur)


def diagnose_inference_drift(
    inference_df: pd.DataFrame,
    reference: dict,
    train_ids: set[str] | frozenset[str] | None = None,
) -> dict:
    X = build_features(inference_df)
    numeric_results = {}
    for col, profile in reference.get("numeric", {}).items():
        if col == "snapshot_reference":
            vals = inference_df["data16"].astype(float) + inference_df["data17"].astype(float)
        elif col in X.columns:
            vals = X[col]
        else:
            vals = inference_df[col]
        psi = _numeric_psi(vals, profile)
        x = pd.to_numeric(vals, errors="coerce").to_numpy(dtype=float)
        finite = x[np.isfinite(x)]
        numeric_results[col] = {
            "psi": psi,
            "status": "warning" if psi >= PSI_WARNING else "watch" if psi >= PSI_WATCH else "ok",
            "below_train_min_share": float((finite < profile["edges"][0]).mean()) if finite.size else 0.0,
            "above_train_max_share": float((finite > profile["edges"][-1]).mean()) if finite.size else 0.0,
        }

    category_results = {}
    for col, profile in reference.get("categorical", {}).items():
        known = set(profile.get("categories", []))
        current = inference_df[col].map(_category_token).astype(str)
        unknown = ~current.isin(known)
        category_results[col] = {
            "unknown_count": int(unknown.sum()),
            "unknown_share": float(unknown.mean()),
        }

    new_ids = None
    if train_ids is not None:
        ids = set(inference_df[ID_COL].astype(str))
        new_count = len(ids - set(train_ids))
        new_ids = {"new_count": int(new_count), "new_share": float(new_count / max(len(ids), 1))}

    max_psi = max((v["psi"] for v in numeric_results.values()), default=0.0)
    max_unknown = max((v["unknown_share"] for v in category_results.values()), default=0.0)
    overall = (
        "warning" if max_psi >= PSI_WARNING or max_unknown >= 0.05
        else "watch" if max_psi >= PSI_WATCH or max_unknown >= 0.01
        else "ok"
    )
    return {
        "overall_status": overall,
        "numeric_psi": numeric_results,
        "unknown_categories": category_results,
        "new_devices": new_ids,
    }


def compare_snapshots(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    train_ids = set(train_df[ID_COL].astype(str))
    test_ids = set(test_df[ID_COL].astype(str))
    shared = train_ids & test_ids
    result = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "shared_id_count": int(len(shared)),
        "new_test_id_count": int(len(test_ids - train_ids)),
        "new_test_id_share": float(len(test_ids - train_ids) / max(len(test_ids), 1)),
        "train_only_id_count": int(len(train_ids - test_ids)),
    }
    if shared:
        train_idx = train_df.set_index(ID_COL)
        test_idx = test_df.set_index(ID_COL)
        common = list(shared)
        delta = test_idx.loc[common, SNAPSHOT_TIME_COL].astype(float) - train_idx.loc[common, SNAPSHOT_TIME_COL].astype(float)
        result["shared_device_data16_delta"] = {
            "count": int(delta.notna().sum()),
            "negative_count": int(delta.lt(0).sum()),
            "zero_count": int(delta.eq(0).sum()),
            "positive_count": int(delta.gt(0).sum()),
            "min": float(delta.min()),
            "median": float(delta.median()),
            "p05": float(delta.quantile(0.05)),
            "p95": float(delta.quantile(0.95)),
            "max": float(delta.max()),
        }
        delta18 = test_idx.loc[common, "data18"].astype(float) - train_idx.loc[common, "data18"].astype(float)
        result["shared_device_data18_delta"] = {
            "count": int(delta18.notna().sum()),
            "unchanged_count": int(delta18.eq(0).sum()),
            "changed_count": int(delta18.ne(0).sum()),
            "median": float(delta18.median()),
        }
    for split_name, frame in (("train", train_df), ("test", test_df)):
        reference = frame["data16"].astype(float) + frame["data17"].astype(float)
        result[f"{split_name}_data16_plus_data17"] = {
            "min": float(reference.min()),
            "median": float(reference.median()),
            "max": float(reference.max()),
            "nunique": int(reference.nunique()),
        }
    return result
