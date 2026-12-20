"""Schema validation and input diagnostics."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .schema import (
    ADD_COLS,
    DATA_COLS,
    EVENT_COLS,
    FLAG_COLS,
    ID_COL,
    LABEL_COL,
    POWER_ON_TIME_COL,
    REQUIRED_FEATURE_COLS,
    SNAPSHOT_TIME_COL,
)


class SchemaError(ValueError):
    """Raised when an input snapshot cannot be safely processed."""


@dataclass
class ValidationDiagnostics:
    rows: int
    dropped_index_columns: list[str]
    label_was_present: bool
    duplicate_ids: int
    missing_cells: int
    future_event_rows: int
    data16_before_data18_rows: int
    data16_before_data18_share: float


def _drop_index_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    cols = [c for c in df.columns if c.startswith("Unnamed:")]
    return df.drop(columns=cols), cols


def validate_snapshot(
    frame: pd.DataFrame,
    *,
    role: str,
    max_bad_age_share: float = 0.01,
) -> tuple[pd.DataFrame, ValidationDiagnostics]:
    """Validate and normalize a raw snapshot.

    `label` is required and validated only for training. For inference it is
    dropped immediately if supplied. No target statistics are calculated.
    """
    if role not in {"train", "predict", "audit"}:
        raise ValueError("role must be one of: train, predict, audit")
    df, dropped = _drop_index_columns(frame.copy())
    label_was_present = LABEL_COL in df.columns

    if role == "predict" and label_was_present:
        df = df.drop(columns=[LABEL_COL])
    elif role == "audit" and label_was_present:
        # Audit mode is for feature distribution checks. The target is never
        # inspected, even when it is physically present in the source file.
        df = df.drop(columns=[LABEL_COL])

    missing = [c for c in REQUIRED_FEATURE_COLS if c not in df.columns]
    if missing:
        raise SchemaError(f"Missing required columns: {missing}")
    if role == "train" and LABEL_COL not in df.columns:
        raise SchemaError("Training data must contain the binary 'label' column")
    if df.empty:
        raise SchemaError("Input snapshot is empty")

    df[ID_COL] = df[ID_COL].astype("string")
    if df[ID_COL].isna().any() or df[ID_COL].str.strip().eq("").any():
        raise SchemaError("id contains null or empty values")
    duplicate_ids = int(df[ID_COL].duplicated().sum())
    if duplicate_ids:
        raise SchemaError(f"id must be unique within a snapshot; duplicates={duplicate_ids}")

    numeric_cols = DATA_COLS + FLAG_COLS + ADD_COLS
    for col in numeric_cols:
        try:
            df[col] = pd.to_numeric(df[col], errors="raise")
        except Exception as exc:  # noqa: BLE001
            raise SchemaError(f"Column {col!r} must be numeric: {exc}") from exc
        values = df[col].to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any():
            raise SchemaError(f"Column {col!r} contains +inf or -inf")

    # Categorical flags are integer-coded. Missing values are allowed and
    # converted to an explicit missing category by feature engineering.
    for col in FLAG_COLS:
        vals = df[col].dropna().to_numpy(dtype=float)
        if vals.size and not np.equal(vals, np.floor(vals)).all():
            raise SchemaError(f"Categorical flag {col!r} contains non-integer values")

    for col in (SNAPSHOT_TIME_COL, POWER_ON_TIME_COL):
        if df[col].isna().any():
            raise SchemaError(f"{col} cannot be missing")

    data16 = df[SNAPSHOT_TIME_COL].to_numpy(dtype=float)
    data18 = df[POWER_ON_TIME_COL].to_numpy(dtype=float)
    bad_age = data16 < data18
    bad_age_count = int(bad_age.sum())
    bad_age_share = bad_age_count / len(df)
    if bad_age_share > max_bad_age_share:
        raise SchemaError(
            f"data16 < data18 in {bad_age_count}/{len(df)} rows "
            f"({bad_age_share:.2%}), above allowed {max_bad_age_share:.2%}"
        )

    event_values = df[EVENT_COLS].to_numpy(dtype=float)
    # Events at data16 belong to the label window, so they are not yet usable
    # as snapshot features. Count them with later timestamps.
    future_event_rows = int(((event_values >= data16[:, None]) & (event_values > 0)).any(axis=1).sum())

    if role == "train":
        try:
            y = pd.to_numeric(df[LABEL_COL], errors="raise")
        except Exception as exc:  # noqa: BLE001
            raise SchemaError(f"label must be numeric 0/1: {exc}") from exc
        if y.isna().any() or not y.isin([0, 1]).all():
            raise SchemaError("label must contain only non-null values 0 and 1")
        if y.nunique() != 2:
            raise SchemaError("Training label must contain both classes")
        df[LABEL_COL] = y.astype("int8")

    diagnostics = ValidationDiagnostics(
        rows=len(df),
        dropped_index_columns=dropped,
        label_was_present=label_was_present,
        duplicate_ids=duplicate_ids,
        missing_cells=int(df[REQUIRED_FEATURE_COLS].isna().sum().sum()),
        future_event_rows=future_event_rows,
        data16_before_data18_rows=bad_age_count,
        data16_before_data18_share=bad_age_share,
    )
    return df, diagnostics
