"""Leakage-aware, deterministic feature engineering."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import EVENT_COLS, FLAG_COLS, POWER_ON_TIME_COL, SNAPSHOT_TIME_COL

MISSING_CATEGORY = "__MISSING__"


def _as_category(value: object) -> str:
    if pd.isna(value):
        return MISSING_CATEGORY
    try:
        numeric = float(value)
        if np.isfinite(numeric) and numeric.is_integer():
            return str(int(numeric))
    except (TypeError, ValueError):
        pass
    return str(value)


# Raw clocks. Available for the ablation that shows how badly they overfit
# the T snapshot. They are not part of the shipped feature matrix.
ABSOLUTE_TIME_COLUMNS = (
    "snapshot_time",
    "power_on_time",
    "data17",
    "data17_negative",
    "snapshot_reference",
)


def build_features(raw: pd.DataFrame, *, include_absolute_time: bool = False) -> pd.DataFrame:
    """Create model features from one snapshot.

    `id` and `label` are never copied into the feature matrix. A zero event
    timestamp means the event is absent. Deltas are measured from data16 and
    only for timestamps that are positive and not in the future; missing
    deltas stay NaN.

    Absolute clocks are omitted by default. data16 and data18 move the whole
    fleet between T and T+1, and data17 does not keep the same relationship
    to data16 across the two snapshots. `device_age = data16 - data18` is the
    relative quantity that remains meaningful. Pass include_absolute_time
    only for the controlled ablation.
    """
    required = [SNAPSHOT_TIME_COL, POWER_ON_TIME_COL, *EVENT_COLS, "data17", "add1", "add2", *FLAG_COLS]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"Cannot build features; missing columns: {missing}")

    X = pd.DataFrame(index=raw.index)
    data16 = pd.to_numeric(raw[SNAPSHOT_TIME_COL], errors="coerce").astype(float)
    data18 = pd.to_numeric(raw[POWER_ON_TIME_COL], errors="coerce").astype(float)

    X["device_age"] = data16 - data18
    X["device_age_negative"] = (X["device_age"] < 0).astype("int8")
    if include_absolute_time:
        data17 = pd.to_numeric(raw["data17"], errors="coerce").astype(float)
        X["snapshot_time"] = data16
        X["power_on_time"] = data18
        X["data17"] = data17
        X["data17_negative"] = (data17 < 0).astype("int8")
        X["snapshot_reference"] = data16 + data17

    deltas: list[pd.Series] = []
    presence: list[pd.Series] = []
    future: list[pd.Series] = []
    past: list[pd.Series] = []
    for col in EVENT_COLS:
        timestamp = pd.to_numeric(raw[col], errors="coerce").astype(float)
        is_present = timestamp.notna() & timestamp.gt(0)
        is_future = is_present & timestamp.gt(data16)
        is_past_or_current = is_present & timestamp.le(data16)
        delta = (data16 - timestamp).where(is_past_or_current)

        X[f"{col}_present"] = is_present.astype("int8")
        X[f"{col}_future"] = is_future.astype("int8")
        X[f"{col}_delta"] = delta
        presence.append(is_present.astype("int8"))
        future.append(is_future.astype("int8"))
        past.append(is_past_or_current.astype("int8"))
        deltas.append(delta)

    delta_frame = pd.concat(deltas, axis=1)
    presence_frame = pd.concat(presence, axis=1)
    future_frame = pd.concat(future, axis=1)
    past_frame = pd.concat(past, axis=1)
    X["event_count"] = presence_frame.sum(axis=1)
    X["past_event_count"] = past_frame.sum(axis=1)
    X["future_event_count"] = future_frame.sum(axis=1)
    X["event_delta_min"] = delta_frame.min(axis=1, skipna=True)
    X["event_delta_max"] = delta_frame.max(axis=1, skipna=True)
    X["event_delta_mean"] = delta_frame.mean(axis=1, skipna=True)
    X["event_delta_std"] = delta_frame.std(axis=1, skipna=True)
    X["last_event_delta"] = X["event_delta_min"]

    add1 = pd.to_numeric(raw["add1"], errors="coerce").astype(float)
    add2 = pd.to_numeric(raw["add2"], errors="coerce").astype(float)
    X["add1"] = add1
    X["add1_signed_log"] = np.sign(add1) * np.log1p(np.abs(add1))
    X["add1_is_zero"] = add1.eq(0).astype("int8")
    X["add2"] = add2
    X["add2_signed_log"] = np.sign(add2) * np.log1p(np.abs(add2))
    X["add2_is_zero"] = add2.eq(0).astype("int8")

    for col in FLAG_COLS:
        X[col] = raw[col].map(_as_category).astype("object")

    # Guard against accidental target/identifier inclusion in future edits.
    forbidden = {"id", "label", "Unnamed: 0"}
    leaked = forbidden.intersection(X.columns)
    if leaked:
        raise AssertionError(f"Forbidden columns entered feature matrix: {sorted(leaked)}")
    return X


def categorical_feature_names() -> list[str]:
    return list(FLAG_COLS)
