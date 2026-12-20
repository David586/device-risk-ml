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
    # Descending score, then ascending id, then original position.
    positions = np.arange(len(ids))
    order = np.lexsort((positions, ids, -scores))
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


def order_indices_by_id(indices: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Sort indices by device id, then by the original index."""
    indices = np.asarray(indices)
    if indices.size == 0:
        return indices
    id_values = np.asarray(ids).astype(str)[indices]
    order = np.lexsort((indices, id_values))
    return indices[order]


def select_latest_state_per_id(
    indices: np.ndarray,
    ids: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """Keep one row per id: the latest snapshot time, then the smallest index.

    The rule uses only reconstructed state time. Labels and model scores are
    ignored. The result does not depend on the input row order.
    """
    indices = np.asarray(indices)
    if indices.size == 0:
        return indices
    ids = np.asarray(ids).astype(str)
    times = np.asarray(times, dtype=float)
    order = np.lexsort((indices, -times[indices], ids[indices]))
    chosen: list[int] = []
    seen: set[str] = set()
    for idx in indices[order]:
        device_id = str(ids[idx])
        if device_id in seen:
            continue
        seen.add(device_id)
        chosen.append(int(idx))
    return np.asarray(chosen, dtype=int)


def sample_share_mix(
    known_indices: np.ndarray,
    new_indices: np.ndarray,
    *,
    new_share: float,
    seed: int,
    ids: np.ndarray | None = None,
) -> np.ndarray:
    """Draw a mixed index set with the T+1 known/new shares.

    Sampling is without replacement. If `ids` is given, both index sets are
    ordered by device id first, so the draw does not depend on row order.
    Duplicate ids are not created when either side is smaller than the target.
    """
    known_indices = np.asarray(known_indices)
    new_indices = np.asarray(new_indices)
    if known_indices.size == 0 or new_indices.size == 0:
        raise ValueError("Both known and new index sets must be non-empty")
    if not 0 < float(new_share) < 1:
        raise ValueError("new_share must be between 0 and 1")
    if ids is not None:
        known_indices = order_indices_by_id(known_indices, ids)
        new_indices = order_indices_by_id(new_indices, ids)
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


def queue_composition(ids: np.ndarray, groups: np.ndarray) -> dict:
    """Count rows and unique devices in a mixed known/new queue."""
    ids = np.asarray(ids).astype(str)
    groups = np.asarray(groups)
    if len(ids) != len(groups):
        raise ValueError("ids and groups must have equal length")
    known = groups == "known"
    new = groups == "new"
    unique_ids = int(np.unique(ids).size) if len(ids) else 0
    known_unique = int(np.unique(ids[known]).size) if known.any() else 0
    new_unique = int(np.unique(ids[new]).size) if new.any() else 0
    return {
        "rows": int(len(ids)),
        "unique_ids": unique_ids,
        "known_rows": int(known.sum()),
        "new_rows": int(new.sum()),
        "known_unique_ids": known_unique,
        "new_unique_ids": new_unique,
        "duplicate_id_rows": int(len(ids) - unique_ids),
        "new_row_share": float(new.mean()) if len(ids) else 0.0,
        "new_device_share": float(new_unique / unique_ids) if unique_ids else 0.0,
        "known_new_id_overlap": int(len(set(ids[known]).intersection(ids[new]))),
    }


def assert_unique_device_queue(ids: np.ndarray, groups: np.ndarray) -> dict:
    """Fail if a device-level queue repeats an id or mixes the two groups."""
    composition = queue_composition(ids, groups)
    if composition["duplicate_id_rows"]:
        raise ValueError(f"Device queue contains duplicate ids: {composition}")
    if composition["known_new_id_overlap"]:
        raise ValueError(f"Known and new queue ids overlap: {composition}")
    if composition["known_rows"] != composition["known_unique_ids"]:
        raise ValueError(f"Known queue rows are not unique devices: {composition}")
    if composition["new_rows"] != composition["new_unique_ids"]:
        raise ValueError(f"New queue rows are not unique devices: {composition}")
    return composition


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


def _cluster_row_indices(ids: np.ndarray) -> list[np.ndarray]:
    ids = np.asarray(ids, dtype=str)
    _, inverse = np.unique(ids, return_inverse=True)
    return [np.flatnonzero(inverse == cluster) for cluster in range(int(inverse.max()) + 1)]


def _precision_at_alert_rate(y: np.ndarray, scores: np.ndarray, ids: np.ndarray, alert_rate: float) -> float:
    k = top_k_count(len(y), alert_rate=alert_rate)
    if k == 0:
        return 0.0
    _, order = rank_scores(scores, ids)
    return float(y[order[:k]].mean())


def bootstrap_precision_delta(
    y_true,
    scores_a,
    scores_b,
    ids,
    *,
    alert_rate: float = 0.10,
    n_bootstrap: int = 1000,
    seed: int = 42,
    cluster_by_id: bool = True,
    margin: float = 0.01,
) -> dict:
    """Paired bootstrap of Precision@alert_rate for two score vectors.

    When `cluster_by_id` is true, devices are resampled as units so several
    reconstructed states of the same device are not treated as independent.
    """
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    ids = np.asarray(ids, dtype=str)
    if not (len(y) == len(a) == len(b) == len(ids)):
        raise ValueError("Bootstrap arrays must have equal length")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    point_a = _precision_at_alert_rate(y, a, ids, alert_rate)
    point_b = _precision_at_alert_rate(y, b, ids, alert_rate)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_bootstrap, dtype=float)
    values_a = np.empty(n_bootstrap, dtype=float)
    values_b = np.empty(n_bootstrap, dtype=float)
    if cluster_by_id:
        clusters = _cluster_row_indices(ids)
        n_clusters = len(clusters)
        for i in range(n_bootstrap):
            chosen = rng.integers(0, n_clusters, size=n_clusters)
            index = np.concatenate([clusters[j] for j in chosen])
            values_a[i] = _precision_at_alert_rate(y[index], a[index], ids[index], alert_rate)
            values_b[i] = _precision_at_alert_rate(y[index], b[index], ids[index], alert_rate)
            deltas[i] = values_b[i] - values_a[i]
    else:
        n = len(y)
        for i in range(n_bootstrap):
            index = rng.integers(0, n, size=n)
            values_a[i] = _precision_at_alert_rate(y[index], a[index], ids[index], alert_rate)
            values_b[i] = _precision_at_alert_rate(y[index], b[index], ids[index], alert_rate)
            deltas[i] = values_b[i] - values_a[i]
    return {
        "n": int(len(y)),
        "n_bootstrap": int(n_bootstrap),
        "cluster_by_id": bool(cluster_by_id),
        "alert_rate": float(alert_rate),
        "precision_a": float(point_a),
        "precision_b": float(point_b),
        "delta_b_minus_a": float(point_b - point_a),
        "delta_mean": float(deltas.mean()),
        "delta_ci_low": float(np.quantile(deltas, 0.025)),
        "delta_ci_high": float(np.quantile(deltas, 0.975)),
        "precision_a_ci_low": float(np.quantile(values_a, 0.025)),
        "precision_a_ci_high": float(np.quantile(values_a, 0.975)),
        "precision_b_ci_low": float(np.quantile(values_b, 0.025)),
        "precision_b_ci_high": float(np.quantile(values_b, 0.975)),
        "share_delta_above_margin": float((deltas > margin).mean()),
        "margin": float(margin),
    }


def select_queue_alerts(
    scores,
    ids,
    groups,
    *,
    alert_rate: float = 0.10,
    policy: str = "global",
    min_new_budget_share: float | None = None,
) -> np.ndarray:
    """Return a boolean alert mask for one Top-K policy.

    `global` ranks the whole park. `group` splits the same budget in proportion
    to group size and ranks inside each group. `hybrid` keeps the global ranking
    unless new devices would receive less than `min_new_budget_share` of the
    budget; then the reserved new-device slots are filled first.
    """
    scores = np.asarray(scores, dtype=float)
    ids = np.asarray(ids, dtype=str)
    groups = np.asarray(groups)
    if not (len(scores) == len(ids) == len(groups)):
        raise ValueError("Queue arrays must have equal length")
    if policy not in {"global", "group", "hybrid"}:
        raise ValueError("policy must be global, group, or hybrid")
    k = top_k_count(len(scores), alert_rate=alert_rate)
    selected = np.zeros(len(scores), dtype=bool)
    if k == 0:
        return selected
    _, order = rank_scores(scores, ids)
    if policy == "global":
        selected[order[:k]] = True
        return selected

    new_mask = groups == "new"
    known_mask = ~new_mask
    if policy == "group":
        k_new = int(round(k * float(new_mask.mean()))) if new_mask.any() else 0
        k_new = min(max(k_new, 0), int(new_mask.sum()), k)
        k_known = min(k - k_new, int(known_mask.sum()))
        if k_new:
            new_order = order[new_mask[order]]
            selected[new_order[:k_new]] = True
        if k_known:
            known_order = order[known_mask[order]]
            selected[known_order[:k_known]] = True
        return selected

    if min_new_budget_share is None or not 0 <= float(min_new_budget_share) <= 1:
        raise ValueError("hybrid policy requires min_new_budget_share between 0 and 1")
    selected[order[:k]] = True
    reserved = min(int(np.ceil(k * float(min_new_budget_share))), int(new_mask.sum()), k)
    if int((selected & new_mask).sum()) >= reserved:
        return selected
    selected[:] = False
    new_order = order[new_mask[order]]
    selected[new_order[:reserved]] = True
    remaining = k - reserved
    if remaining:
        leftover = order[~selected[order]]
        selected[leftover[:remaining]] = True
    return selected


def evaluate_queue_policy(
    y_true,
    scores,
    ids,
    groups,
    *,
    alert_rate: float = 0.10,
    policy: str = "global",
    min_new_budget_share: float | None = None,
) -> dict:
    """Score one queue policy with the same labels used for champion selection."""
    y = np.asarray(y_true, dtype=int)
    selected = select_queue_alerts(
        scores, ids, groups,
        alert_rate=alert_rate, policy=policy, min_new_budget_share=min_new_budget_share,
    )
    groups = np.asarray(groups)
    k = int(selected.sum())
    found = int(y[selected].sum())
    breakdown = {}
    for name in _unique_preserve_order(groups):
        mask = groups == name
        alerts = int((selected & mask).sum())
        group_found = int(y[selected & mask].sum())
        breakdown[str(name)] = {
            "n": int(mask.sum()),
            "alerts": alerts,
            "precision_in_alerts": float(group_found / alerts) if alerts else 0.0,
            "found_events": group_found,
        }
    return {
        "policy": policy,
        "min_new_budget_share": None if min_new_budget_share is None else float(min_new_budget_share),
        "k": k,
        "precision_at_k": float(found / k) if k else 0.0,
        "found_events": found,
        "groups": breakdown,
    }
