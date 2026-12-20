"""Time-aware and stratified fit/calibration/evaluation splits."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def temporal_three_way_split(
    df: pd.DataFrame,
    fit_fraction: float = 0.70,
    calibration_fraction: float = 0.15,
    time_col: str = "data16",
    purge_horizon: int | None = 365,
):
    if not 0 < fit_fraction < 1 or not 0 < calibration_fraction < 1 or fit_fraction + calibration_fraction >= 1:
        raise ValueError("Invalid temporal split fractions")
    if time_col not in df.columns:
        raise ValueError(f"Temporal split column {time_col!r} is missing")
    if purge_horizon is not None and purge_horizon < 0:
        raise ValueError("purge_horizon must be >= 0")
    counts = df.groupby(time_col, sort=True).size().sort_index()
    if len(counts) < 3:
        raise ValueError("Temporal split requires at least three distinct data16 values")
    cumulative = counts.cumsum().to_numpy()
    n = len(df)
    first_idx = int(np.searchsorted(cumulative, n * fit_fraction, side="left"))
    second_target = n * (fit_fraction + calibration_fraction)
    second_idx = int(np.searchsorted(cumulative, second_target, side="left"))
    first_idx = min(first_idx, len(counts) - 3)
    second_idx = max(first_idx + 1, min(second_idx, len(counts) - 2))
    first_cut = float(counts.index[first_idx])
    second_cut = float(counts.index[second_idx])
    time = df[time_col].astype(float)
    evaluation_mask = time.gt(second_cut).to_numpy()
    eval_start = float(time[evaluation_mask].min())

    embargo_mask = np.zeros(len(df), dtype=bool)
    matured_until = None
    if purge_horizon:
        # A label is treated as known only after the full horizon. Fit and
        # calibration may use a row only when that moment is not after the
        # first evaluation timestamp. Rows in between stay unused.
        matured_until = eval_start - float(purge_horizon)
        matured_mask = time.le(matured_until).to_numpy() & ~evaluation_mask
        embargo_mask = ~(matured_mask | evaluation_mask)
        matured_counts = counts[counts.index.astype(float) <= matured_until]
        if len(matured_counts) < 2:
            raise ValueError("Temporal purge leaves fewer than two matured timestamps for fit and calibration")
        cal_target = float(matured_counts.sum()) * (calibration_fraction / (fit_fraction + calibration_fraction))
        matured_cumulative = matured_counts.cumsum().to_numpy()
        cal_idx = int(np.searchsorted(matured_cumulative, matured_counts.sum() - cal_target, side="left"))
        cal_idx = min(max(cal_idx, 1), len(matured_counts) - 1)
        first_cut = float(matured_counts.index[cal_idx - 1])
        fit_mask = time.le(first_cut).to_numpy()
        calibration_mask = (time.gt(first_cut) & time.le(matured_until)).to_numpy()
        second_cut = float(matured_until)
    else:
        fit_mask = time.le(first_cut).to_numpy()
        calibration_mask = (time.gt(first_cut) & time.le(second_cut)).to_numpy()

    split = _validate_masks(
        df, fit_mask, calibration_mask, evaluation_mask, f"temporal:{time_col}", first_cut, second_cut,
        embargo_mask=embargo_mask,
    )
    split["eval_cut"] = float(counts.index[second_idx])
    split["eval_start"] = eval_start
    split["purge_horizon"] = int(purge_horizon or 0)
    split["matured_until"] = matured_until
    split["embargo_rows"] = int(embargo_mask.sum())
    return split


def stratified_three_way_split(df: pd.DataFrame, seed: int = 42):
    indices = np.arange(len(df))
    y = df["label"].to_numpy()
    fit_cal_idx, eval_idx = train_test_split(indices, test_size=0.15, random_state=seed, stratify=y)
    fit_idx, cal_idx = train_test_split(fit_cal_idx, test_size=(0.15 / 0.85), random_state=seed, stratify=y[fit_cal_idx])
    fit_mask = np.zeros(len(df), dtype=bool); fit_mask[fit_idx] = True
    cal_mask = np.zeros(len(df), dtype=bool); cal_mask[cal_idx] = True
    eval_mask = np.zeros(len(df), dtype=bool); eval_mask[eval_idx] = True
    split = _validate_masks(df, fit_mask, cal_mask, eval_mask, "stratified", None, None)
    split["eval_cut"] = None
    split["eval_start"] = None
    split["purge_horizon"] = 0
    split["matured_until"] = None
    split["embargo_rows"] = 0
    return split


def _validate_masks(df, fit_mask, cal_mask, eval_mask, scheme, first_cut, second_cut, embargo_mask=None):
    masks = [fit_mask, cal_mask, eval_mask]
    names = ["fit", "calibration", "evaluation"]
    for mask, name in zip(masks, names):
        if int(mask.sum()) < 20:
            raise ValueError(f"{name} split is too small ({int(mask.sum())} rows)")
        classes = np.unique(df.loc[mask, "label"])
        if len(classes) < 2:
            raise ValueError(f"{name} split has one class; choose another validation scheme or inspect temporal label drift")
    if np.any(fit_mask & cal_mask) or np.any(fit_mask & eval_mask) or np.any(cal_mask & eval_mask):
        raise AssertionError("Split masks overlap")
    assigned = fit_mask | cal_mask | eval_mask
    if embargo_mask is None:
        if not assigned.all():
            raise AssertionError("Split masks do not cover the dataset")
    else:
        if np.any(assigned & embargo_mask):
            raise AssertionError("Embargo rows leaked into a model block")
        if not (assigned | embargo_mask).all():
            raise AssertionError("Split masks and embargo do not cover the dataset")
    sizes = {name: int(mask.sum()) for name, mask in zip(names, masks)}
    if embargo_mask is not None:
        sizes["embargo"] = int(embargo_mask.sum())
    return {
        "fit": fit_mask,
        "calibration": cal_mask,
        "evaluation": eval_mask,
        "embargo": embargo_mask if embargo_mask is not None else np.zeros(len(df), dtype=bool),
        "scheme": scheme,
        "first_cut": first_cut,
        "second_cut": second_cut,
        "time_column": scheme.split(":", 1)[1] if scheme.startswith("temporal:") else None,
        "sizes": sizes,
    }
