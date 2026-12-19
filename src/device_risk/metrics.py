"""Evaluation metrics and deterministic Top-K policy."""
from __future__ import annotations

import math
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def top_k_count(n_rows: int, *, alert_rate: float | None = None, top_k: int | None = None) -> int:
    if n_rows < 0:
        raise ValueError("n_rows cannot be negative")
    if (alert_rate is None) == (top_k is None):
        raise ValueError("Specify exactly one of alert_rate or top_k")
    if top_k is not None:
        if top_k < 0:
            raise ValueError("top_k must be >= 0")
        return min(int(top_k), n_rows)
    if not math.isfinite(float(alert_rate)) or not 0 <= float(alert_rate) <= 1:
        raise ValueError("alert_rate must be a finite value between 0 and 1")
    # Floor enforces a hard upper bound on the share of alerts.
    return min(int(math.floor(n_rows * float(alert_rate))), n_rows)


def rank_scores(scores: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = np.asarray(scores, dtype=float)
    ids = np.asarray(ids, dtype=str)
    if len(scores) != len(ids):
        raise ValueError("scores and ids must have equal length")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    # Descending score, then ascending id makes ties fully deterministic.
    order = np.lexsort((ids, -scores))
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks, order


def ranking_metrics(y_true, scores, ids, alert_rates=(0.01, 0.05, 0.10, 0.20), calibrated_probabilities=None) -> dict:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    probability = s if calibrated_probabilities is None else np.asarray(calibrated_probabilities, dtype=float)
    ids = np.asarray(ids, dtype=str)
    if len(y) == 0 or len(y) != len(s):
        raise ValueError("Invalid evaluation arrays")
    if np.unique(y).size < 2:
        raise ValueError("Evaluation labels must contain both classes")

    probability = np.clip(probability, 1e-8, 1 - 1e-8)
    order_by_probability = np.argsort(probability)
    calibration_bins = []
    absolute_gap = 0.0
    for indices in np.array_split(order_by_probability, min(10, len(y))):
        if len(indices) == 0:
            continue
        predicted_mean = float(probability[indices].mean())
        observed_rate = float(y[indices].mean())
        absolute_gap += len(indices) / len(y) * abs(predicted_mean - observed_rate)
        calibration_bins.append({
            "n": int(len(indices)),
            "mean_predicted": predicted_mean,
            "observed_rate": observed_rate,
        })
    result = {
        "n": int(len(y)),
        "positive_count": int(y.sum()),
        "positive_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s)),
        "brier": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, probability)),
        "ece": float(absolute_gap),
        "calibration_bins": calibration_bins,
    }
    _, order = rank_scores(s, ids)
    by_budget = {}
    positives = int(y.sum())
    for rate in alert_rates:
        k = top_k_count(len(y), alert_rate=rate)
        selected = y[order[:k]] if k else np.array([], dtype=int)
        tp = int(selected.sum())
        precision = tp / k if k else 0.0
        recall = tp / positives if positives else 0.0
        by_budget[f"{rate:.0%}"] = {
            "alert_rate": float(rate),
            "k": int(k),
            "alerts": int(k),
            "precision_at_k": float(precision),
            "recall_at_k": float(recall),
            "lift_at_k": float(precision / y.mean()) if y.mean() > 0 and k else 0.0,
        }
    result["top_k"] = by_budget
    return result


def sample_share_mix(
    known_indices: np.ndarray,
    new_indices: np.ndarray,
    *,
    new_share: float,
    seed: int,
) -> np.ndarray:
    """Draw a mixed index set with the T+1 known/new device shares."""
    known_indices = np.asarray(known_indices)
    new_indices = np.asarray(new_indices)
    if known_indices.size == 0 or new_indices.size == 0:
        raise ValueError("Both known and new index sets must be non-empty")
    if not 0 < float(new_share) < 1:
        raise ValueError("new_share must be between 0 and 1")
    rng = np.random.default_rng(seed)
    target_new = int(round(known_indices.size * float(new_share) / (1.0 - float(new_share))))
    if target_new <= new_indices.size:
        chosen_new = rng.choice(new_indices, size=max(target_new, 1), replace=False)
        chosen_known = known_indices
    else:
        chosen_new = new_indices
        target_known = int(round(new_indices.size * (1.0 - float(new_share)) / float(new_share)))
        target_known = min(max(target_known, 1), known_indices.size)
        chosen_known = rng.choice(known_indices, size=target_known, replace=False)
    mixed = np.concatenate([np.asarray(chosen_known), np.asarray(chosen_new)])
    mixed.sort()
    return mixed


def queue_group_breakdown(y_true, scores, ids, groups, *, alert_rate: float = 0.10) -> dict:
    """Describe how a single Top-K queue spends its budget across groups."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    ids = np.asarray(ids, dtype=str)
    groups = np.asarray(groups)
    if not (len(y) == len(s) == len(ids) == len(groups)):
        raise ValueError("Queue arrays must have equal length")
    _, order = rank_scores(s, ids)
    k = top_k_count(len(y), alert_rate=alert_rate)
    selected = np.zeros(len(y), dtype=bool)
    if k:
        selected[order[:k]] = True
    breakdown = {}
    for name in _unique_preserve_order(groups):
        mask = groups == name
        alerts = int((selected & mask).sum())
        found = int(y[selected & mask].sum())
        breakdown[str(name)] = {
            "n": int(mask.sum()),
            "alerts": alerts,
            "alert_share_in_group": float(alerts / mask.sum()) if mask.any() else 0.0,
            "alert_share_of_queue": float(alerts / k) if k else 0.0,
            "precision_in_alerts": float(found / alerts) if alerts else 0.0,
            "found_events": found,
            "recall_in_group": float(found / y[mask].sum()) if y[mask].sum() else 0.0,
        }
    return {"k": int(k), "alert_rate": float(alert_rate), "groups": breakdown}


def _unique_preserve_order(values: np.ndarray) -> list:
    seen = []
    for value in values.tolist():
        if value not in seen:
            seen.append(value)
    return seen
