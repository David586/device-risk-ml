"""Labeled device history reconstructed from a later snapshot.

`data1`-`data15` store the first time each event type was seen and are never
overwritten, so the state of a device at any earlier moment `c` is the same
row with every event at or after `c` removed. The training target is "the
next new event type occurs within LABEL_HORIZON of data16" (it reproduces the
train labels from the T+1 timestamps), so for every event except the latest
one the label of the reconstructed state is fully observed in the snapshot.

The T+1 snapshot places data16 1..T1_MAX_GAP after the latest event. The
reconstruction anchors each row the same way: c = event + gap, gap drawn
uniformly from 1..T1_MAX_GAP. Columns that change for the same device between
snapshots (flag18, flag19, add1, add2) cannot be rolled back to `c`; they are
blanked in reconstructed rows and must not be model features.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .schema import EVENT_COLS, ID_COL, LABEL_COL, POWER_ON_TIME_COL, SNAPSHOT_TIME_COL

LOG = logging.getLogger(__name__)

LABEL_HORIZON = 365
T1_MAX_GAP = 89
MIN_EVENTS = 2
TIME_VARYING_COLUMNS = ("flag18", "flag19", "add1", "add2")
TIME_VARYING_FEATURES = (
    "flag18", "flag19",
    "add1", "add1_signed_log", "add1_is_zero",
    "add2", "add2_signed_log", "add2_is_zero",
)
ANCHOR_COL = "history_anchor_time"


def _sorted_event_times(frame: pd.DataFrame) -> np.ndarray:
    events = frame[EVENT_COLS].to_numpy(dtype=float)
    events = np.where(events > 0, events, np.inf)
    return np.sort(events, axis=1)


def reconstruct_history(
    snapshot: pd.DataFrame,
    *,
    seed: int,
    horizon: int = LABEL_HORIZON,
    max_gap: int = T1_MAX_GAP,
    min_events: int = MIN_EVENTS,
) -> pd.DataFrame:
    """Return past states of every device in `snapshot` with observed labels.

    One row per (device, anchor event) where the device already had at least
    `min_events` event types and a later event exists in the snapshot. The
    snapshot's own `label` column, if present, is never read.
    """
    if max_gap < 1:
        raise ValueError("max_gap must be positive")
    source = snapshot.drop(columns=[LABEL_COL], errors="ignore").reset_index(drop=True)
    if source.empty:
        return source.assign(**{LABEL_COL: pd.Series(dtype=int), ANCHOR_COL: pd.Series(dtype=float)})

    rng = np.random.default_rng(seed)
    raw_events = source[EVENT_COLS].to_numpy(dtype=float)
    ordered = _sorted_event_times(source)
    power_on = pd.to_numeric(source[POWER_ON_TIME_COL], errors="coerce").to_numpy(dtype=float)

    parts: list[pd.DataFrame] = []
    for anchor_idx in range(ordered.shape[1] - 1):
        anchor = ordered[:, anchor_idx]
        next_event = ordered[:, anchor_idx + 1]
        cut = anchor + rng.integers(1, max_gap + 1, size=len(source))
        # A next event before `cut` means the device would already be in the
        # following state at `cut`; that state is produced by a later anchor.
        keep = np.isfinite(next_event) & (next_event >= cut) & (cut >= power_on)
        if not keep.any():
            continue
        cut_kept = cut[keep]
        events = raw_events[keep]
        past = (events > 0) & (events < cut_kept[:, None])
        enough = past.sum(axis=1) >= min_events
        if not enough.any():
            continue

        rows = source.loc[keep].copy()
        rows[EVENT_COLS] = np.where(past, events, 0).astype("int64")
        last_event = np.where(past, events, -np.inf).max(axis=1)
        rows[SNAPSHOT_TIME_COL] = cut_kept.astype("int64")
        rows["data17"] = (cut_kept - last_event).astype("int64")
        for col in TIME_VARYING_COLUMNS:
            rows[col] = np.nan
        rows[LABEL_COL] = ((next_event[keep] - cut_kept) <= horizon).astype("int64")
        rows[ANCHOR_COL] = anchor[keep]
        parts.append(rows.loc[enough])

    if not parts:
        return source.iloc[0:0].assign(**{LABEL_COL: pd.Series(dtype=int), ANCHOR_COL: pd.Series(dtype=float)})
    history = pd.concat(parts, ignore_index=True)
    history = history.sort_values([ID_COL, ANCHOR_COL], kind="mergesort").reset_index(drop=True)
    LOG.info(
        "Reconstructed %d labeled states from %d devices; positive rate=%.4f",
        len(history), history[ID_COL].nunique(), float(history[LABEL_COL].mean()),
    )
    return history


def audit_reconstructed_labels(
    history: pd.DataFrame,
    snapshot: pd.DataFrame,
    *,
    horizon: int = LABEL_HORIZON,
) -> dict:
    """Check that reconstructed labels are fully observed in the later snapshot.

    A reconstructed state is created only when a later event is already visible.
    A negative label is valid only when that next event was observed after the
    full horizon. A positive label may be assigned as soon as the event appears,
    even if the remaining observation window is shorter than `horizon`.
    The snapshot `label` column, if present, is never read.
    """
    source = snapshot.drop(columns=[LABEL_COL], errors="ignore")
    empty = {
        "rows": 0,
        "rows_without_next_event": 0,
        "negative_rows": 0,
        "positive_rows": 0,
        "negative_incomplete_horizon": 0,
        "negative_without_next_event": 0,
        "positive_incomplete_horizon": 0,
        "states_after_last_event": 0,
        "observation_horizon_min": None,
        "observation_horizon_median": None,
        "ok": True,
    }
    if history.empty:
        return empty

    src = source.set_index(ID_COL)
    ids = history[ID_COL]
    observation_end = ids.map(src[SNAPSHOT_TIME_COL]).to_numpy(dtype=float)
    cut = history[SNAPSHOT_TIME_COL].to_numpy(dtype=float)
    labels = history[LABEL_COL].to_numpy(dtype=int)
    events = src.loc[ids, EVENT_COLS].to_numpy(dtype=float)
    future = np.where((events > 0) & (events >= cut[:, None]), events, np.inf)
    next_event = future.min(axis=1)
    has_next = np.isfinite(next_event)
    last_event = np.where(events > 0, events, -np.inf).max(axis=1)
    observed_horizon = observation_end - cut
    incomplete = observation_end < (cut + float(horizon))
    negatives = labels == 0
    positives = labels == 1
    audit = {
        "rows": int(len(history)),
        "rows_without_next_event": int((~has_next).sum()),
        "negative_rows": int(negatives.sum()),
        "positive_rows": int(positives.sum()),
        "negative_incomplete_horizon": int((negatives & incomplete).sum()),
        "negative_without_next_event": int((negatives & ~has_next).sum()),
        "positive_incomplete_horizon": int((positives & incomplete).sum()),
        "states_after_last_event": int((cut > last_event).sum()),
        "observation_horizon_min": float(observed_horizon.min()),
        "observation_horizon_median": float(np.median(observed_horizon)),
    }
    audit["ok"] = (
        audit["rows_without_next_event"] == 0
        and audit["negative_incomplete_horizon"] == 0
        and audit["negative_without_next_event"] == 0
        and audit["states_after_last_event"] == 0
    )
    return audit


def check_label_rule(train: pd.DataFrame, later: pd.DataFrame, *, horizon: int = LABEL_HORIZON) -> dict:
    """Compare train with its replay from the later snapshot.

    Uses train labels and later-snapshot features only. Returns the share of
    common devices whose train events equal the later events masked at
    data16, and the share whose label equals "a new event type in
    [data16, data16 + horizon]".
    """
    merged = train[[ID_COL, SNAPSHOT_TIME_COL, LABEL_COL, *EVENT_COLS]].merge(
        later[[ID_COL, *EVENT_COLS]], on=ID_COL, suffixes=("_t", "_t1"),
    )
    if merged.empty:
        return {"common_devices": 0, "events_replayed_share": None, "label_rule_agreement": None}
    cut = merged[SNAPSHOT_TIME_COL].to_numpy(dtype=float)[:, None]
    before = merged[[f"{c}_t" for c in EVENT_COLS]].to_numpy(dtype=float)
    after = merged[[f"{c}_t1" for c in EVENT_COLS]].to_numpy(dtype=float)
    replay = np.where((after > 0) & (after < cut), after, 0)
    events_match = (replay == np.where(before > 0, before, 0)).all(axis=1)
    rule = ((after >= cut) & (after <= cut + horizon) & (before <= 0)).any(axis=1)
    return {
        "common_devices": int(len(merged)),
        "events_replayed_share": float(events_match.mean()),
        "label_rule_agreement": float((rule == merged[LABEL_COL].to_numpy(dtype=bool)).mean()),
    }


def summarize_history_coverage(
    snapshot: pd.DataFrame,
    history: pd.DataFrame,
    *,
    min_events: int = MIN_EVENTS,
    max_gap: int = T1_MAX_GAP,
) -> dict:
    """Count which snapshot devices entered the reconstructed history sample.

    A reconstructed state is created only when a later event is already visible
    and the device already had at least `min_events` event types. Devices whose
    last two events are closer than the drawn gap can drop out of the sample.
    The snapshot `label` column, if present, is never read.
    """
    source = snapshot.drop(columns=[LABEL_COL], errors="ignore")
    n_devices = int(source[ID_COL].nunique()) if len(source) else 0
    empty = {
        "snapshot_devices": n_devices,
        "history_rows": 0,
        "history_devices": 0,
        "coverage_share": 0.0 if n_devices else None,
        "excluded_devices": n_devices,
        "min_events": int(min_events),
        "max_gap": int(max_gap),
        "excluded_fewer_than_min_events": 0,
        "excluded_no_observable_next_event_state": n_devices,
        "excluded_gap_dependent": 0,
        "always_coverable_devices": 0,
        "gap_dependent_devices": 0,
        "note": (
            "history states with observable next event; devices without a later "
            "event in the snapshot are not in this sample"
        ),
    }
    if source.empty:
        return empty

    events = source[EVENT_COLS].to_numpy(dtype=float)
    ordered = np.sort(np.where(events > 0, events, np.inf), axis=1)
    n_event_types = np.isfinite(ordered).sum(axis=1)
    last = np.full(len(source), np.nan)
    previous = np.full(len(source), np.nan)
    enough = n_event_types >= 1
    last[enough] = ordered[np.arange(len(source))[enough], n_event_types[enough] - 1]
    has_prev = n_event_types >= 2
    previous[has_prev] = ordered[np.arange(len(source))[has_prev], n_event_types[has_prev] - 2]
    last_gap = last - previous

    covered_ids = set(history[ID_COL].astype(str)) if len(history) else set()
    ids = source[ID_COL].astype(str).to_numpy()
    covered = np.array([device_id in covered_ids for device_id in ids], dtype=bool)
    fewer_than_min = n_event_types < min_events
    # After the penultimate event a device with min_events+? : need min_events past
    # types, so at least min_events+1 event types and a later event.
    can_have_state = n_event_types >= (min_events + 1)
    always_coverable = can_have_state & np.isfinite(last_gap) & (last_gap > max_gap)
    gap_dependent = can_have_state & np.isfinite(last_gap) & (last_gap <= max_gap)
    excluded = ~covered
    history_devices = int(len(covered_ids))
    return {
        "snapshot_devices": n_devices,
        "history_rows": int(len(history)),
        "history_devices": history_devices,
        "coverage_share": float(history_devices / n_devices) if n_devices else None,
        "excluded_devices": int(excluded.sum()),
        "min_events": int(min_events),
        "max_gap": int(max_gap),
        "excluded_fewer_than_min_events": int((excluded & fewer_than_min).sum()),
        "excluded_no_observable_next_event_state": int((excluded & ~can_have_state & ~fewer_than_min).sum()),
        "excluded_gap_dependent": int((excluded & gap_dependent).sum()),
        "always_coverable_devices": int(always_coverable.sum()),
        "gap_dependent_devices": int(gap_dependent.sum()),
        "gap_dependent_covered": int((covered & gap_dependent).sum()),
        "note": (
            "history states with observable next event; devices without a later "
            "event after a reconstructable state are not in this sample"
        ),
    }


def _quantile_summary(values: np.ndarray) -> dict:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {"n": 0, "median": None, "p05": None, "p95": None, "mean": None}
    return {
        "n": int(finite.size),
        "median": float(np.median(finite)),
        "p05": float(np.quantile(finite, 0.05)),
        "p95": float(np.quantile(finite, 0.95)),
        "mean": float(finite.mean()),
    }


def _event_count_distribution(n_event_types: np.ndarray) -> dict[str, int]:
    counts = pd.Series(n_event_types).value_counts().sort_index()
    return {str(int(key)): int(value) for key, value in counts.items()}


def profile_history_representativeness(
    snapshot: pd.DataFrame,
    history: pd.DataFrame,
) -> dict:
    """Compare covered and excluded snapshot devices without reading labels.

    The comparison uses only snapshot features available at T+1: event counts,
    device age, recency of the latest event, and the gap between the last two
    events. It does not assign labels to excluded devices.
    """
    source = snapshot.drop(columns=[LABEL_COL], errors="ignore")
    if source.empty:
        return {"covered": {}, "excluded": {}, "all_new": {}, "gap_rule": {}, "last_state_vs_snapshot": {}}

    events = source[EVENT_COLS].to_numpy(dtype=float)
    ordered = np.sort(np.where(events > 0, events, np.inf), axis=1)
    n_event_types = np.isfinite(ordered).sum(axis=1)
    last = np.full(len(source), np.nan)
    previous = np.full(len(source), np.nan)
    enough = n_event_types >= 1
    last[enough] = ordered[np.arange(len(source))[enough], n_event_types[enough] - 1]
    has_prev = n_event_types >= 2
    previous[has_prev] = ordered[np.arange(len(source))[has_prev], n_event_types[has_prev] - 2]
    snapshot_time = pd.to_numeric(source[SNAPSHOT_TIME_COL], errors="coerce").to_numpy(dtype=float)
    power_on = pd.to_numeric(source[POWER_ON_TIME_COL], errors="coerce").to_numpy(dtype=float)
    recency = snapshot_time - last
    age = snapshot_time - power_on
    last_gap = last - previous

    covered_ids = set(history[ID_COL].astype(str)) if len(history) else set()
    ids = source[ID_COL].astype(str).to_numpy()
    covered = np.array([device_id in covered_ids for device_id in ids], dtype=bool)

    def block(mask: np.ndarray) -> dict:
        return {
            "devices": int(mask.sum()),
            "event_count": _event_count_distribution(n_event_types[mask]),
            "device_age": _quantile_summary(age[mask]),
            "last_event_delta": _quantile_summary(recency[mask]),
            "last_event_gap": _quantile_summary(last_gap[mask]),
            "data16": _quantile_summary(snapshot_time[mask]),
        }

    reconstructed_recency = None
    last_state_delta = None
    last_state_equals_snapshot = None
    if len(history):
        hist_events = history[EVENT_COLS].to_numpy(dtype=float)
        hist_last = np.where(hist_events > 0, hist_events, -np.inf).max(axis=1)
        reconstructed_recency = history[SNAPSHOT_TIME_COL].to_numpy(dtype=float) - hist_last
        latest = (
            history.sort_values([ID_COL, SNAPSHOT_TIME_COL], kind="mergesort")
            .groupby(ID_COL, as_index=False)
            .tail(1)
        )
        merged = latest[[ID_COL, SNAPSHOT_TIME_COL]].merge(
            source[[ID_COL, SNAPSHOT_TIME_COL]], on=ID_COL, suffixes=("_hist", "_snapshot"),
        )
        last_state_delta = (
            merged[f"{SNAPSHOT_TIME_COL}_snapshot"].to_numpy(dtype=float)
            - merged[f"{SNAPSHOT_TIME_COL}_hist"].to_numpy(dtype=float)
        )
        last_state_equals_snapshot = float((last_state_delta == 0).mean()) if len(last_state_delta) else None

    return {
        "all_new": block(np.ones(len(source), dtype=bool)),
        "covered": block(covered),
        "excluded": block(~covered),
        "gap_rule": {
            "reconstructed_recency": _quantile_summary(
                reconstructed_recency if reconstructed_recency is not None else np.array([])
            ),
            "snapshot_recency": _quantile_summary(recency),
            "note": (
                "Each reconstructed state draws an independent gap uniformly from "
                "1..max_gap after its anchor event. The same seed reproduces the same gaps."
            ),
        },
        "last_state_vs_snapshot": {
            "devices": 0 if last_state_delta is None else int(len(last_state_delta)),
            "snapshot_minus_last_reconstructed_data16": _quantile_summary(
                last_state_delta if last_state_delta is not None else np.array([])
            ),
            "share_last_state_equals_snapshot": last_state_equals_snapshot,
            "note": (
                "The latest reconstructed state is the maximum reconstructed data16, "
                "not the T+1 snapshot row. The chosen state depends on the seeded gap."
            ),
        },
    }


def device_group_masks(ids: pd.Series, *, seed: int, fractions: tuple[float, float] = (0.70, 0.15)) -> dict[str, np.ndarray]:
    """Split rows into fit / calibration / evaluation by device, not by row."""
    unique_ids = np.array(sorted(pd.Series(ids).astype(str).unique()))
    order = np.random.default_rng(seed).permutation(len(unique_ids))
    n_fit = int(round(len(unique_ids) * fractions[0]))
    n_cal = int(round(len(unique_ids) * fractions[1]))
    block = np.empty(len(unique_ids), dtype=object)
    block[order[:n_fit]] = "fit"
    block[order[n_fit:n_fit + n_cal]] = "calibration"
    block[order[n_fit + n_cal:]] = "evaluation"
    lookup = dict(zip(unique_ids, block))
    assigned = pd.Series(ids).astype(str).map(lookup).to_numpy()
    return {name: assigned == name for name in ("fit", "calibration", "evaluation")}
