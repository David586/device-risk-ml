"""Train, compare and persist the champion model.

Example:
  python -m device_risk.train --train train_binar.csv --test test_binar.csv
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn

from .drift import build_drift_reference, compare_snapshots, diagnose_inference_drift
from .features import build_features
from .history import (
    LABEL_HORIZON,
    MIN_EVENTS,
    T1_MAX_GAP,
    TIME_VARYING_FEATURES,
    audit_reconstructed_labels,
    check_label_rule,
    device_group_masks,
    profile_history_representativeness,
    reconstruct_history,
    summarize_history_coverage,
)
from .io import read_snapshot_csv
from .metrics import (
    assert_unique_device_queue,
    bootstrap_precision_delta,
    evaluate_queue_policy,
    queue_composition,
    queue_group_breakdown,
    ranking_metrics,
    sample_share_mix,
    select_latest_state_per_id,
)
from .models import (
    apply_calibrator,
    fit_model,
    fit_monotonic_calibrator,
    make_candidate,
    predict_raw_probability,
)
from .schema import DEFAULT_ALERT_RATE, DEFAULT_SEED, LABEL_COL
from .splitting import stratified_three_way_split, temporal_three_way_split
from .validation import validate_snapshot

LOG = logging.getLogger("device_risk.train")
# Simple models first. choose_champion keeps the earliest model that is
# within PRECISION_MARGIN of the best Precision@10%.
MODEL_NAMES = ("dummy_prior", "device_age_rule", "logistic_regression", "catboost")
PRECISION_MARGIN = 0.01
# On T+1 every device had an event within a few dozen time units of data16,
# while T spans up to ~1800. Metrics restricted to evaluation rows inside the
# T+1 recency range show how the ranking transfers to that support.
RECENCY_FEATURE = "last_event_delta"
SUPPORT_SLICE = "t1_support_slice"
HISTORY_SLICE = "new_device_history_slice"
GLOBAL_QUEUE = "t1_global_queue"
GLOBAL_QUEUE_ROW_SAMPLE = "t1_global_queue_row_sample"
QUEUE_STATE_RULE = "latest_reconstructed_data16"
SELECTION_RULE = (
    "максимальный Precision@10% на срезе блока оценки, похожем на T+1 (если test передан), "
    "иначе на всём блоке оценки; с историей новых устройств — Precision@10% одной общей очереди "
    "уникальных устройств, куда входят известные устройства среза, похожего на T+1, и по одному "
    "последнему допустимому состоянию отложенных новых устройств в долях парка T+1; при равенстве "
    "решает PR-AUC той же очереди; более простая модель остаётся, если отстаёт не больше чем на "
    "1 процентный пункт Precision@10%"
)
FINAL_FIT_SCOPES = ("fit_block", "all")
BOOTSTRAP_ROUNDS = 1000
HYBRID_NEW_BUDGET_SHARES = (0.10, 0.15, 0.20)
STABILITY_MODELS = ("logistic_regression", "catboost")


def selection_basis(comparison: dict, new_device_share: float | None = None) -> str:
    """Use the T+1-like slices when every candidate has metrics on them."""
    has_support = all(comparison[name].get(SUPPORT_SLICE) for name in MODEL_NAMES)
    has_history = all(comparison[name].get(HISTORY_SLICE) for name in MODEL_NAMES)
    has_global = all(comparison[name].get(GLOBAL_QUEUE) for name in MODEL_NAMES)
    if has_support and has_history and has_global and new_device_share is not None:
        return GLOBAL_QUEUE
    if has_support:
        return SUPPORT_SLICE
    return "evaluation"


def choose_champion(comparison: dict, new_device_share: float | None = None) -> str:
    """Pick the operating model. The margin is fixed before seeing scores.

    With reconstructed history the T+1 queue is one ranked list, so the
    champion is chosen by Precision@10% of that mixed queue.
    """
    basis = selection_basis(comparison, new_device_share)

    def block(name: str) -> dict:
        if basis == GLOBAL_QUEUE:
            return comparison[name][GLOBAL_QUEUE]
        if basis == SUPPORT_SLICE:
            return comparison[name][SUPPORT_SLICE]
        return comparison[name]

    def precision(name: str) -> float:
        return float(block(name)["top_k"]["10%"]["precision_at_k"])

    def quality(name: str) -> tuple[float, float]:
        chosen = block(name)
        return (precision(name), float(chosen["pr_auc"]))

    best = max(MODEL_NAMES, key=quality)
    best_precision = precision(best)
    eligible = [
        name for name in MODEL_NAMES
        if best_precision - precision(name) <= PRECISION_MARGIN
    ]
    return eligible[0]


def _fit_provenance(
    *,
    train_block_sizes: dict[str, int],
    history: pd.DataFrame | None,
    history_masks: dict[str, np.ndarray] | None,
    final_fit: str,
    final_fit_rows: int,
    train_rows: int,
) -> dict:
    """Count how train and reconstructed rows enter the saved model."""
    history_rows = 0 if history is None else int(len(history))
    if final_fit == "fit_block":
        train_final = train_block_sizes["fit"]
        note = (
            "Финальная модель обучена на блоке fit. Калибровка, оценка и embargo в обучение не входят."
        )
    else:
        train_final = train_rows - train_block_sizes["calibration"]
        if history is None or history_masks is None:
            history_final = 0
            history_excluded = 0
        else:
            history_excluded = int(history_masks["calibration"].sum())
            history_final = history_rows - history_excluded
        note = (
            "Финальная модель обучена на всех строках, кроме блока калибровки. "
            "Для истории новых устройств исключены все состояния калибровочных устройств, "
            "включая строки, которые не входили в калибровку из-за незрелой к началу оценки метки."
        )
        sources = [
            {
                "source": "train",
                "total": train_rows,
                "excluded": train_rows - train_final,
                "final_fit": train_final,
            },
            {
                "source": "reconstructed_history",
                "total": history_rows,
                "excluded": history_rows - history_final,
                "final_fit": history_final,
            },
        ]
        return {
            "final_fit": final_fit,
            "sources": sources,
            "total_rows": train_rows + history_rows,
            "excluded_rows": (train_rows + history_rows) - final_fit_rows,
            "final_fit_rows": final_fit_rows,
            "note": note,
        }

    history_final = final_fit_rows - train_final
    sources = [
        {
            "source": "train",
            "total": train_rows,
            "excluded": train_rows - train_final,
            "final_fit": train_final,
        },
        {
            "source": "reconstructed_history",
            "total": history_rows,
            "excluded": history_rows - history_final,
            "final_fit": history_final,
        },
    ]
    return {
        "final_fit": final_fit,
        "sources": sources,
        "total_rows": train_rows + history_rows,
        "excluded_rows": (train_rows + history_rows) - final_fit_rows,
        "final_fit_rows": final_fit_rows,
        "note": note,
    }


def _model_stability(
    *,
    y: np.ndarray,
    ids: np.ndarray,
    eval_mask: np.ndarray,
    support_in_eval: np.ndarray | None,
    history_eval_mask: np.ndarray | None,
    mix_positions: np.ndarray | None,
    candidate_scores: dict[str, dict],
    seed: int,
    row_sample_positions: np.ndarray | None = None,
) -> dict | None:
    left, right = STABILITY_MODELS
    if left not in candidate_scores or right not in candidate_scores:
        return None
    slices: dict[str, dict] = {}

    def add_slice(name: str, mask_or_index, score_key: str, cluster_by_id: bool, index_is_positions: bool = False) -> None:
        scores_a = candidate_scores[left][score_key]
        scores_b = candidate_scores[right][score_key]
        if scores_a is None or scores_b is None:
            return
        if index_is_positions:
            positions = mask_or_index
            y_slice = y[positions]
            id_slice = ids[positions]
        elif score_key == "support":
            y_slice = y[eval_mask][mask_or_index]
            id_slice = ids[eval_mask][mask_or_index]
        elif score_key == "history":
            y_slice = y[history_eval_mask]
            id_slice = ids[history_eval_mask]
        else:
            y_slice = y[eval_mask]
            id_slice = ids[eval_mask]
        if len(y_slice) < 2 or np.unique(y_slice).size < 2:
            return
        slices[name] = bootstrap_precision_delta(
            y_slice, scores_a, scores_b, id_slice,
            n_bootstrap=BOOTSTRAP_ROUNDS, seed=seed, cluster_by_id=cluster_by_id,
            margin=PRECISION_MARGIN,
        )

    add_slice("evaluation", eval_mask, "evaluation", cluster_by_id=False)
    if support_in_eval is not None:
        add_slice("t1_support_slice", support_in_eval, "support", cluster_by_id=False)
    if history_eval_mask is not None:
        add_slice("new_device_history_slice", history_eval_mask, "history", cluster_by_id=True)
    if mix_positions is not None:
        add_slice("t1_global_queue", mix_positions, "mix", cluster_by_id=True, index_is_positions=True)
    if row_sample_positions is not None:
        add_slice(
            "t1_global_queue_row_sample", row_sample_positions, "mix_row_sample",
            cluster_by_id=True, index_is_positions=True,
        )
    if not slices:
        return None
    return {
        "model_a": left,
        "model_b": right,
        "n_bootstrap": BOOTSTRAP_ROUNDS,
        "seed": int(seed),
        "slices": slices,
    }


def _queue_policies(
    *,
    y: np.ndarray,
    ids: np.ndarray,
    mix_positions: np.ndarray | None,
    mix_groups: np.ndarray | None,
    candidate_scores: dict[str, dict],
) -> dict | None:
    if mix_positions is None or mix_groups is None:
        return None
    policies: dict[str, list[dict]] = {}
    for name in STABILITY_MODELS:
        scores = candidate_scores.get(name, {}).get("mix")
        if scores is None:
            continue
        rows = [
            evaluate_queue_policy(y[mix_positions], scores, ids[mix_positions], mix_groups, policy="global"),
            evaluate_queue_policy(y[mix_positions], scores, ids[mix_positions], mix_groups, policy="group"),
        ]
        for share in HYBRID_NEW_BUDGET_SHARES:
            rows.append(evaluate_queue_policy(
                y[mix_positions], scores, ids[mix_positions], mix_groups,
                policy="hybrid", min_new_budget_share=share,
            ))
        policies[name] = rows
    return policies or None


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _write_training_report(
    reports_dir: Path,
    results: dict,
    split: dict,
    champion: str,
    final_calibration: dict,
    ablation_results: list[dict],
    history_info: dict | None = None,
    extras: dict | None = None,
) -> None:
    extras = extras or {}
    reports_dir.mkdir(parents=True, exist_ok=True)
    new_device_share = history_info["new_device_share_t1"] if history_info else None
    basis = selection_basis(results, new_device_share)
    rows = []
    for name, metrics in results.items():
        row = {"model": name}
        row.update({
            k: v for k, v in metrics.items()
            if k not in {
                "top_k", "calibration_bins", SUPPORT_SLICE, HISTORY_SLICE, GLOBAL_QUEUE, GLOBAL_QUEUE_ROW_SAMPLE,
            }
        })
        for budget, values in metrics["top_k"].items():
            row[f"precision_at_{budget}"] = values["precision_at_k"]
            row[f"recall_at_{budget}"] = values["recall_at_k"]
            row[f"alerts_at_{budget}"] = values["alerts"]
        for prefix, key in (
            ("t1_support", SUPPORT_SLICE),
            ("new_device_history", HISTORY_SLICE),
            ("t1_global_queue", GLOBAL_QUEUE),
        ):
            block = metrics.get(key)
            if block:
                row[f"{prefix}_n"] = block["n"]
                row[f"{prefix}_positive_rate"] = block["positive_rate"]
                row[f"{prefix}_roc_auc"] = block["roc_auc"]
                row[f"{prefix}_pr_auc"] = block["pr_auc"]
                row[f"{prefix}_precision_at_10%"] = block["top_k"]["10%"]["precision_at_k"]
                row[f"{prefix}_recall_at_10%"] = block["top_k"]["10%"]["recall_at_k"]
                row[f"{prefix}_found_at_10%"] = int(round(
                    block["top_k"]["10%"]["precision_at_k"] * block["top_k"]["10%"]["k"]
                ))
        rows.append(row)
    pd.DataFrame(rows).to_csv(reports_dir / "model_comparison.csv", index=False)
    calibration_rows = []
    for name, metrics in results.items():
        for bin_number, values in enumerate(metrics.get("calibration_bins", []), start=1):
            calibration_rows.append({"model": name, "bin": bin_number, **values})
    pd.DataFrame(calibration_rows).to_csv(reports_dir / "calibration_table.csv", index=False)
    pd.DataFrame(ablation_results).to_csv(reports_dir / "feature_ablation.csv", index=False)

    summary = {
        "validation_scheme": split["scheme"],
        "split_sizes": split["sizes"],
        "split_positive_rates": split.get("class_rates", {}),
        "first_cut": split["first_cut"],
        "second_cut": split["second_cut"],
        "eval_cut": split.get("eval_cut"),
        "eval_start": split.get("eval_start"),
        "purge_horizon": split.get("purge_horizon", 0),
        "matured_until": split.get("matured_until"),
        "embargo_rows": split.get("embargo_rows", 0),
        "time_column": split.get("time_column", split["scheme"]),
        "t1_recency_cap": split.get("t1_recency_cap"),
        "champion_model": champion,
        "selection_basis": basis,
        "selection_rule": SELECTION_RULE,
        "model_metrics": results,
        "feature_ablation": ablation_results,
        "final_calibration": final_calibration,
        "history_from_test": history_info,
        "train_block_sizes": extras.get("train_block_sizes"),
        "fit_provenance": extras.get("fit_provenance"),
        "model_stability": extras.get("model_stability"),
        "queue_policies": extras.get("queue_policies"),
        "queue_construction": extras.get("queue_construction"),
        "experiment_config": extras.get("experiment_config"),
    }
    _write_json(reports_dir / "training_summary.json", summary)

    lines = [
        "# Результаты обучения",
        "",
        f"- Валидация: схема `{split['scheme']}`, три блока (обучение / калибровка / оценка).",
        f"- Размеры блоков: `{split['sizes']}`.",
        *(
            [
                (
                    f"- Исходное разбиение train: fit {extras['train_block_sizes']['fit']}, "
                    f"calibration {extras['train_block_sizes']['calibration']}, "
                    f"evaluation {extras['train_block_sizes']['evaluation']}, "
                    f"embargo {extras['train_block_sizes']['embargo']}; "
                    f"сумма {sum(extras['train_block_sizes'].values())}. "
                    "После добавления созревшей истории новых устройств fit и calibration увеличиваются. "
                    "Исходные train-строки повторно не используются. Evaluation в этой шапке — только известные устройства."
                )
            ]
            if extras.get("train_block_sizes") and history_info else []
        ),
        f"- Доля положительного класса по блокам: `{split.get('class_rates', {})}`.",
        f"- Временная координата: `{split.get('time_column')}`; границы разреза: `{split.get('first_cut')}`, `{split.get('second_cut')}`.",
        (
            f"- Purge: горизонт `{split.get('purge_horizon')}`, метки обучения и калибровки созревают не позже `{split.get('matured_until')}`, "
            f"оценка начинается с `{split.get('eval_start')}`, в embargo `{split.get('embargo_rows', 0)}` строк. "
            "В обучение блока fit не входят метки, которые к началу оценки ещё не могли быть известны."
            if split.get("purge_horizon") else
            "- Purge по горизонту метки для этой схемы не применялся."
        ),
        f"- Чемпион: **{champion}** (метрики выбора: `{basis}`).",
        f"- Правило отбора: {SELECTION_RULE}.",
        f"- Доля положительного класса на блоке оценки: `{split.get('class_rates', {}).get('evaluation')}`. У постоянного скора precision близок к этой доле, поэтому каждую модель сравнивайте с `dummy_prior`.",
        (
            "- Сохранённая модель обучена только на блоке обучения и откалибрована только на блоке калибровки."
            if final_calibration["final_fit"] == "fit_block" else
            f"- После выбора чемпион переобучен на {final_calibration['final_fit_rows']} строках без блока калибровки. "
            "Метрики в таблицах относятся к модели с блока обучения, не к переобученному артефакту. "
            "Изотонический калибратор после переобучения заново строится по сырым скорам уже переобученной модели "
            "на том же отложенном блоке калибровки, который в финальное обучение не входит. "
            "`risk_score` всё равно нельзя читать как вероятность T+1: калибровка видела только proxy-выборку. "
            "Решение принимается по `risk_rank`."
        ),
        "- Блок оценки также участвует в выборе чемпиона, поэтому метрика победителя слегка оптимистична.",
        "- `risk_rank` при инференсе — это порядок по сырому скору. Изотоническая калибровка не меняет порядок устройств и записывает только `risk_score`.",
        "",
        "## Сравнение моделей",
        "",
        "| Модель | ROC-AUC | PR-AUC | Brier | ECE | Precision@1% | Recall@1% | Precision@5% | Recall@5% | Precision@10% | Recall@10% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in results.items():
        k = m["top_k"]
        lines.append(
            f"| {name} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['brier']:.4f} | {m['ece']:.4f} | "
            f"{k['1%']['precision_at_k']:.4f} | {k['1%']['recall_at_k']:.4f} | "
            f"{k['5%']['precision_at_k']:.4f} | {k['5%']['recall_at_k']:.4f} | "
            f"{k['10%']['precision_at_k']:.4f} | {k['10%']['recall_at_k']:.4f} |"
        )
    support_rows = [(name, m["t1_support_slice"]) for name, m in results.items() if m.get("t1_support_slice")]
    if support_rows:
        lines += [
            "",
            "## Срез, похожий на T+1",
            "",
            f"Строки блока оценки, у которых `{RECENCY_FEATURE}` не больше максимума на T+1 "
            f"(`{split.get('t1_recency_cap')}`). Граница взята из признаков test, разметка test не читалась. "
            + (
                "Чемпион выбирается по этой таблице." if basis == SUPPORT_SLICE else
                "Эта таблица — диагностика известных устройств. Чемпион выбирается по общей очереди T+1."
            ),
            "",
            "| Модель | Строк | Доля класса | ROC-AUC | PR-AUC | Brier | ECE | Precision@10% | Recall@10% | Найдено событий |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, s in support_rows:
            found = int(round(s["top_k"]["10%"]["precision_at_k"] * s["top_k"]["10%"]["k"]))
            lines.append(
                f"| {name} | {s['n']} | {s['positive_rate']:.4f} | {s['roc_auc']:.4f} | "
                f"{s['pr_auc']:.4f} | {s['brier']:.4f} | {s['ece']:.4f} | "
                f"{s['top_k']['10%']['precision_at_k']:.4f} | "
                f"{s['top_k']['10%']['recall_at_k']:.4f} | {found} |"
            )
    history_rows = [(name, m[HISTORY_SLICE]) for name, m in results.items() if m.get(HISTORY_SLICE)]
    if history_rows and history_info:
        lines += [
            "",
            "## История новых устройств T+1",
            "",
            f"Прошлые состояния устройств, которых нет в train, восстановлены по их строкам T+1: в признаках остаются "
            f"только события строго раньше момента `событие + 1..{history_info['max_gap']}`; метка — следующее новое "
            f"событие в пределах {history_info['horizon']}. Колонка `label` из test не читалась. "
            "Это трансдуктивная схема: прошлые состояния тех же новых устройств, для которых затем строится прогноз T+1, "
            "могут входить в обучение. Метка берётся только из уже наблюдаемого следующего события; признаки — только из прошлого относительно `c`. "
            f"Состояние строится только если следующее событие уже видно в снимке T+1; отсутствие события после последнего "
            f"снимка нулём не кодируется. "
            f"Блоки разбиты по устройствам. В fit и calibration входят только состояния, чья метка созрела к началу оценки. "
            f"Восстановлено строк: {history_info['rows']} "
            f"(устройств {history_info['devices']}, доля класса {history_info['positive_rate']:.4f}). "
            f"Доля новых устройств на T+1: {history_info['new_device_share_t1']:.4f}. "
            "Это оценка history states with observable next event, не качество на всех новых устройствах T+1.",
        ]
        coverage = history_info.get("coverage") or {}
        if coverage:
            lines += [
                "",
                "Покрытие исторической выборки новых устройств:",
                "",
                f"- новых устройств на T+1: {coverage['snapshot_devices']};",
                f"- устройств с хотя бы одним восстановленным состоянием: {coverage['history_devices']} "
                f"({coverage['coverage_share']:.4f});",
                f"- исключено устройств: {coverage['excluded_devices']};",
                f"- из них меньше {coverage['min_events']} типов событий: {coverage['excluded_fewer_than_min_events']};",
                f"- нет наблюдаемого следующего события после состояния с достаточной историей: "
                f"{coverage['excluded_no_observable_next_event_state']};",
                f"- исключены из-за случайного отступа при близких последних событиях: "
                f"{coverage['excluded_gap_dependent']};",
                f"- устройств, где покрытие зависит от seed отступа 1..{coverage['max_gap']}: "
                f"{coverage['gap_dependent_devices']}.",
                "Выборка не заполняется искусственными метками. Для независимой оценки всех новых устройств нужен срез T+2 "
                "или отдельная схема с цензурированием.",
            ]
        representativeness = history_info.get("representativeness") or {}
        if representativeness:
            covered = representativeness.get("covered") or {}
            excluded = representativeness.get("excluded") or {}
            gap_rule = representativeness.get("gap_rule") or {}
            last_state = representativeness.get("last_state_vs_snapshot") or {}
            rec = gap_rule.get("reconstructed_recency") or {}
            snap = gap_rule.get("snapshot_recency") or {}
            delta = last_state.get("snapshot_minus_last_reconstructed_data16") or {}
            lines += [
                "",
                "Сравнение покрытых и исключённых новых устройств по признакам T+1, без чтения `label`:",
                "",
                f"- покрытые ({covered.get('devices')}): возраст медиана {covered.get('device_age', {}).get('median')}, "
                f"среднее {covered.get('device_age', {}).get('mean')}; "
                f"давность последнего события медиана {covered.get('last_event_delta', {}).get('median')}; "
                f"промежуток между последними событиями медиана {covered.get('last_event_gap', {}).get('median')}; "
                f"число типов событий {covered.get('event_count')};",
                f"- исключённые ({excluded.get('devices')}): возраст медиана {excluded.get('device_age', {}).get('median')}, "
                f"среднее {excluded.get('device_age', {}).get('mean')}; "
                f"давность последнего события медиана {excluded.get('last_event_delta', {}).get('median')}; "
                f"промежуток между последними событиями медиана {excluded.get('last_event_gap', {}).get('median')}; "
                f"число типов событий {excluded.get('event_count')};",
                f"- давность реконструированных состояний: медиана {rec.get('median')}, "
                f"p05 {rec.get('p05')}, p95 {rec.get('p95')}; "
                f"давность на срезе T+1: медиана {snap.get('median')}, p05 {snap.get('p05')}, p95 {snap.get('p95')};",
                f"- последнее реконструированное состояние совпало со строкой T+1 у доли "
                f"{last_state.get('share_last_state_equals_snapshot')}; "
                f"медиана `data16(T+1) - data16(последнее состояние)` = {delta.get('median')}.",
                "Отступ 1..max_gap генерируется отдельно для каждого якорного события одним генератором с фиксированным seed. "
                "Выбор последнего состояния детерминирован при том же seed, но зависит от нарисованного отступа.",
            ]
        audit = history_info.get("label_observation_audit") or {}
        if audit:
            lines += [
                "",
                "Проверка наблюдаемости восстановленных меток:",
                "",
                f"- строк без следующего события: {audit['rows_without_next_event']};",
                f"- отрицательных меток с неполным горизонтом {history_info['horizon']}: {audit['negative_incomplete_horizon']};",
                f"- состояний после последнего события устройства: {audit['states_after_last_event']};",
                f"- положительных меток, где окно наблюдения короче горизонта: {audit['positive_incomplete_horizon']} "
                "(это допустимо: событие уже произошло).",
            ]
        if history_info.get("evaluation_unmatured_rows") is not None:
            lines += [
                "",
                f"В evaluation новых устройств входят {history_info['evaluation_unmatured_rows']} состояний, "
                f"чья метка к началу оценки train ещё не созрела. Их метки при этом полностью наблюдаемы в снимке T+1. "
                f"Состояний evaluation с `c` позже начала оценки: {history_info.get('evaluation_cut_after_eval_start', 0)}.",
            ]
        lines += [
            "",
            "| Модель | Строк | Доля класса | ROC-AUC | PR-AUC | Brier | ECE | Precision@10% | Recall@10% | Найдено событий |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, s in history_rows:
            found = int(round(s["top_k"]["10%"]["precision_at_k"] * s["top_k"]["10%"]["k"]))
            lines.append(
                f"| {name} | {s['n']} | {s['positive_rate']:.4f} | {s['roc_auc']:.4f} | "
                f"{s['pr_auc']:.4f} | {s['brier']:.4f} | {s['ece']:.4f} | "
                f"{s['top_k']['10%']['precision_at_k']:.4f} | "
                f"{s['top_k']['10%']['recall_at_k']:.4f} | {found} |"
            )
    global_rows = [(name, m[GLOBAL_QUEUE]) for name, m in results.items() if m.get(GLOBAL_QUEUE)]
    queue_construction = extras.get("queue_construction") or {}
    if global_rows:
        unique_queue = queue_construction.get("unique_device_queue") or {}
        lines += [
            "",
            "## Общая очередь, похожая на T+1",
            "",
            "Основной сценарий — очередь уникальных устройств. Берутся все известные устройства среза, "
            "похожего на T+1. Для каждого отложенного нового устройства остаётся одно последнее допустимое "
            f"реконструированное состояние (`{QUEUE_STATE_RULE}`): максимальный `data16` среди evaluation-состояний "
            "этого `id`. Метка, скор и качество модели в выборе состояния не участвуют. "
            "Число новых устройств: `round(N_known * p_new / (1 - p_new))`. "
            "Если уникальных новых устройств меньше цели, дубликаты не создаются: берутся все доступные "
            "новые устройства и при необходимости уменьшается число известных. "
            "Precision@10% считается по одной общей сортировке скора — так же, как строится боевая очередь. "
            "Это proxy-оценка на прошлых состояниях, не качество на настоящей разметке T+1. "
            "Последнее реконструированное состояние всё ещё стоит раньше снимка T+1: после последнего "
            "события устройства метка горизонта 365 в снимке не наблюдаема.",
        ]
        if unique_queue:
            lines += [
                "",
                f"- строк в очереди: {unique_queue['rows']}; уникальных `id`: {unique_queue['unique_ids']};",
                f"- известных устройств: {unique_queue['known_unique_ids']}; новых устройств: {unique_queue['new_unique_ids']};",
                f"- доля новых строк: {unique_queue['new_row_share']:.4f}; доля новых устройств: {unique_queue['new_device_share']:.4f};",
                f"- повторных `id`: {unique_queue['duplicate_id_rows']}.",
            ]
        lines += [
            "",
            "| Модель | Строк | Доля класса | ROC-AUC | PR-AUC | Precision@10% | Recall@10% | Найдено событий |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, s in global_rows:
            found = int(round(s["top_k"]["10%"]["precision_at_k"] * s["top_k"]["10%"]["k"]))
            lines.append(
                f"| {name} | {s['n']} | {s['positive_rate']:.4f} | {s['roc_auc']:.4f} | "
                f"{s['pr_auc']:.4f} | {s['top_k']['10%']['precision_at_k']:.4f} | "
                f"{s['top_k']['10%']['recall_at_k']:.4f} | {found} |"
            )
        champion_queue = results.get(champion, {}).get(GLOBAL_QUEUE, {}).get("queue_groups")
        if champion_queue:
            lines += [
                "",
                "Как чемпион делит бюджет общей очереди:",
                "",
                "| Группа | Строк | Алертов | Доля алертов в группе | Precision среди алертов | Recall в группе |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for group_name, values in champion_queue["groups"].items():
                lines.append(
                    f"| {group_name} | {values['n']} | {values['alerts']} | "
                    f"{values['alert_share_in_group']:.4f} | {values['precision_in_alerts']:.4f} | "
                    f"{values['recall_in_group']:.4f} |"
                )
        row_sample_rows = [
            (name, m[GLOBAL_QUEUE_ROW_SAMPLE]) for name, m in results.items() if m.get(GLOBAL_QUEUE_ROW_SAMPLE)
        ]
        row_sample_queue = queue_construction.get("row_sample_queue") or {}
        if row_sample_rows:
            lines += [
                "",
                "### Сравнение с прежней выборкой состояний",
                "",
                "Прежний сценарий выбирал evaluation-состояния новых устройств без возвращения по строкам "
                "и не требовал уникальности `id`. Он сохранён только для сравнения с предыдущими результатами "
                "и не используется при выборе чемпиона.",
            ]
            if row_sample_queue:
                lines += [
                    "",
                    f"- строк: {row_sample_queue['rows']}; уникальных `id`: {row_sample_queue['unique_ids']};",
                    f"- новых строк: {row_sample_queue['new_rows']}; уникальных новых `id`: {row_sample_queue['new_unique_ids']};",
                    f"- доля новых строк: {row_sample_queue['new_row_share']:.4f}; "
                    f"доля новых устройств: {row_sample_queue['new_device_share']:.4f};",
                    f"- повторных `id`: {row_sample_queue['duplicate_id_rows']}.",
                ]
            lines += [
                "",
                "| Модель | Строк | Уникальных id | Precision@10% | Recall@10% | Найдено событий |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for name, s in row_sample_rows:
                found = int(round(s["top_k"]["10%"]["precision_at_k"] * s["top_k"]["10%"]["k"]))
                unique_n = (s.get("queue_composition") or {}).get("unique_ids", s["n"])
                lines.append(
                    f"| {name} | {s['n']} | {unique_n} | "
                    f"{s['top_k']['10%']['precision_at_k']:.4f} | "
                    f"{s['top_k']['10%']['recall_at_k']:.4f} | {found} |"
                )
    provenance = extras.get("fit_provenance")
    if provenance:
        lines += [
            "",
            "## Происхождение строк финального обучения",
            "",
            "| Источник | Всего | Исключено | В финальном обучении |",
            "|---|---:|---:|---:|",
        ]
        for row in provenance["sources"]:
            lines.append(
                f"| {row['source']} | {row['total']} | {row['excluded']} | {row['final_fit']} |"
            )
        lines += [
            f"| Итого | {provenance['total_rows']} | {provenance['excluded_rows']} | {provenance['final_fit_rows']} |",
            "",
            provenance["note"],
        ]
    stability = extras.get("model_stability")
    if stability:
        lines += [
            "",
            "## Устойчивость разницы Logistic Regression и CatBoost",
            "",
            f"Парный bootstrap: {stability['n_bootstrap']} повторных выборок, seed={stability['seed']}. "
            "Для истории новых устройств и общей очереди выборка идёт по `id`. "
            "Сравнивается Precision@10%. Положительная разница означает преимущество CatBoost.",
            "",
            "| Срез | Precision LR | Precision CatBoost | Δ | 95% ДИ Δ | Доля выборок с Δ > 1 п.п. |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, row in stability["slices"].items():
            lines.append(
                f"| {name} | {row['precision_a']:.4f} | {row['precision_b']:.4f} | "
                f"{row['delta_b_minus_a']:.4f} | [{row['delta_ci_low']:.4f}; {row['delta_ci_high']:.4f}] | "
                f"{row['share_delta_above_margin']:.3f} |"
            )
    policies = extras.get("queue_policies")
    if policies:
        lines += [
            "",
            "## Альтернативные политики очереди",
            "",
            "Боевая очередь остаётся общей Top-K без квот. Таблицы ниже только сравнивают, "
            "как тот же бюджет 10% можно разделить между известными и новыми устройствами. "
            "Квоту для эксплуатации должен подтвердить владелец процесса.",
            "",
            "| Модель | Политика | Precision@10% | Найдено событий | Алертов known | Алертов new | Precision new |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for model_name, rows in policies.items():
            for row in rows:
                label = row["policy"]
                if row["min_new_budget_share"] is not None:
                    label = f"hybrid_{int(round(row['min_new_budget_share'] * 100))}%"
                known = row["groups"].get("known", {})
                new = row["groups"].get("new", {})
                lines.append(
                    f"| {model_name} | {label} | {row['precision_at_k']:.4f} | {row['found_events']} | "
                    f"{known.get('alerts', 0)} | {new.get('alerts', 0)} | {new.get('precision_in_alerts', 0.0):.4f} |"
                )
    lines += [
        "",
        "## Как читать метрики",
        "",
        "Precision@10% — рабочая метрика этого исследования: бюджет проверки в этом запуске равен 10% парка. Это экспериментальное допущение, не подтверждённый штат проверок. Recall@10% и число найденных событий показывают, какую долю положительных строк очередь успевает забрать. PR-AUC описывает ранжирование целиком. ROC-AUC — дополнительная метрика. Brier и ECE описывают откалиброванный скор на proxy-выборке; их нужно смотреть отдельно для известных устройств и для истории новых устройств. Порог 0.5 по этому скору не использовать. Рабочее решение — `risk_rank` и `alert`. `risk_score` остаётся относительным скором.",
        "",
        "## Абляции признаков",
        "",
    ]
    if ablation_results:
        lines += [
            "| Эксперимент | Признаков | PR-AUC | Precision@10% | Δ Precision@10% к CatBoost |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in ablation_results:
            lines.append(
                f"| {row['experiment']} | {row['feature_count']} | {row['pr_auc']:.4f} | "
                f"{row['precision_at_10']:.4f} | {row['delta_precision_at_10_vs_full']:.4f} |"
            )
    else:
        lines.append("Абляции для этой схемы не запускались.")
    lines += [
        "",
        "Абляция абсолютного времени добавляет сырые `data16`, `data18`, `data17` и сумму `data16 + data17`. Прирост там означает, что модель использует часы среза T. Эти часы сдвигаются у каждого сохранившегося устройства на T+1, поэтому такой прирост в отгружаемую модель не берётся.",
        *(
            ["", "С историей новых устройств `flag18`, `flag19`, `add1` и `add2` в модель не входят: у одного устройства они меняются между срезами, и для прошлого состояния их не восстановить."]
            if history_info else []
        ),
        "",
        "## Оговорка по калибровке",
        "",
        f"Калибровка финальной модели: `{final_calibration}`. "
        "Калибратор соответствует той модели, которая сохранена в артефакте: после `--final-fit all` он строится по скорам переобученной модели. "
        "Качество калибровки стоит перепроверить, когда появится следующий размеченный срез.",
    ]
    (reports_dir / "analysis_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_training(
    train_path: str,
    model_out: str,
    *,
    test_path: str | None = None,
    validation_scheme: str = "temporal_data16",
    seed: int = DEFAULT_SEED,
    alert_rate: float = DEFAULT_ALERT_RATE,
    catboost_iterations: int = 200,
    catboost_depth: int = 6,
    catboost_verbose: int = 0,
    reports_dir: str = "reports",
    run_ablations: bool = True,
    final_fit: str = "fit_block",
    history_from_test: bool = False,
) -> dict:
    if not 0 < alert_rate <= 1:
        raise ValueError("alert_rate must be greater than 0 and at most 1")
    if final_fit not in FINAL_FIT_SCOPES:
        raise ValueError(f"final_fit must be one of {FINAL_FIT_SCOPES}")
    if history_from_test and not test_path:
        raise ValueError("history_from_test requires test_path")

    train_raw = read_snapshot_csv(train_path, role="train")
    train_df, train_diag = validate_snapshot(train_raw, role="train")

    if validation_scheme == "temporal_data16":
        split = temporal_three_way_split(train_df, time_col="data16", purge_horizon=LABEL_HORIZON)
    elif validation_scheme == "temporal_reference":
        split_frame = train_df.assign(_validation_reference=train_df["data16"] + train_df["data17"])
        split = temporal_three_way_split(split_frame, time_col="_validation_reference", purge_horizon=LABEL_HORIZON)
    elif validation_scheme == "stratified":
        split = stratified_three_way_split(train_df, seed=seed)
    else:
        raise ValueError("validation_scheme must be temporal_data16, temporal_reference, or stratified")
    train_block_sizes = {
        "fit": int(split["fit"].sum()),
        "calibration": int(split["calibration"].sum()),
        "evaluation": int(split["evaluation"].sum()),
        "embargo": int(split["embargo"].sum()),
    }

    test_df = None
    test_diag = None
    history_info = None
    history = None
    model_df = train_df
    n_history = 0
    history_masks = None
    history_matured = None
    if test_path:
        test_raw = read_snapshot_csv(test_path, role="predict")
        test_df, test_diag = validate_snapshot(test_raw, role="predict")
    if history_from_test:
        train_ids = set(train_df["id"].astype(str))
        is_new = ~test_df["id"].astype(str).isin(train_ids)
        rule_check = check_label_rule(train_df, test_df)
        LOG.info("Replay of train from T+1 rows: %s", rule_check)
        # Devices already in train contribute their labeled T row; replaying
        # their history from T+1 would copy the train label into fit blocks.
        history = reconstruct_history(test_df.loc[is_new], seed=seed)
        if history.empty or history[LABEL_COL].nunique() < 2:
            raise ValueError("Reconstructed history of new devices is empty or has a single class")
        label_audit = audit_reconstructed_labels(history, test_df.loc[is_new])
        LOG.info("History label observation audit: %s", label_audit)
        if not label_audit["ok"]:
            raise ValueError(f"Reconstructed history has incompletely observed labels: {label_audit}")
        history_masks = device_group_masks(history["id"], seed=seed)
        eval_start = split.get("eval_start")
        if eval_start is None:
            history_matured = np.ones(len(history), dtype=bool)
        else:
            history_matured = history["data16"].to_numpy(dtype=float) + LABEL_HORIZON <= float(eval_start)
        for block, mask in history_masks.items():
            usable = mask if block == "evaluation" else (mask & history_matured)
            if int(usable.sum()) < 20 or np.unique(history.loc[usable, LABEL_COL]).size < 2:
                raise ValueError(f"History {block} block is too small or has a single class")
        n_history = len(history)
        model_df = pd.concat([train_df, history[train_df.columns]], ignore_index=True)
        coverage = summarize_history_coverage(test_df.loc[is_new], history)
        representativeness = profile_history_representativeness(test_df.loc[is_new], history)
        LOG.info("New-device history coverage: %s", coverage)
        LOG.info("New-device history representativeness: %s", representativeness)
        history_info = {
            "rows": int(n_history),
            "devices": int(history["id"].nunique()),
            "positive_rate": float(history[LABEL_COL].mean()),
            "horizon": LABEL_HORIZON,
            "max_gap": T1_MAX_GAP,
            "min_events": MIN_EVENTS,
            "history_seed": int(seed),
            "new_device_share_t1": float(is_new.mean()),
            "new_devices_t1": int(is_new.sum()),
            "coverage": coverage,
            "representativeness": representativeness,
            "block_sizes": {block: int(mask.sum()) for block, mask in history_masks.items()},
            "matured_block_sizes": {
                "fit": int((history_masks["fit"] & history_matured).sum()),
                "calibration": int((history_masks["calibration"] & history_matured).sum()),
                "evaluation": int(history_masks["evaluation"].sum()),
            },
            "block_positive_rates": {
                block: float(history.loc[mask, LABEL_COL].mean()) for block, mask in history_masks.items()
            },
            "dropped_time_varying_features": list(TIME_VARYING_FEATURES),
            "train_replay_check": rule_check,
            "label_observation_audit": label_audit,
            "evaluation_unmatured_rows": int((history_masks["evaluation"] & ~history_matured).sum()),
            "evaluation_cut_after_eval_start": (
                int((history_masks["evaluation"] & (history["data16"].to_numpy(dtype=float) > float(eval_start))).sum())
                if eval_start is not None else 0
            ),
            "unmatured_calibration_rows": int((history_masks["calibration"] & ~history_matured).sum()),
            "audit_rows_match_history": int(label_audit["rows"]) == int(len(history)),
        }
        eval_history_ids = history.loc[history_masks["evaluation"], "id"].astype(str)
        eval_state_counts = eval_history_ids.value_counts()
        history_info["evaluation_state_distribution"] = {
            "rows": int(len(eval_history_ids)),
            "devices": int(eval_state_counts.size),
            "states_per_device_min": int(eval_state_counts.min()) if len(eval_state_counts) else 0,
            "states_per_device_median": float(eval_state_counts.median()) if len(eval_state_counts) else 0.0,
            "states_per_device_max": int(eval_state_counts.max()) if len(eval_state_counts) else 0,
            "devices_with_multiple_states": int((eval_state_counts > 1).sum()),
        }
        if not history_info["audit_rows_match_history"]:
            raise ValueError("Label observation audit did not cover the reconstructed history used for training")
        LOG.info("History blocks: %s", history_info["block_sizes"])
        LOG.info("Matured history blocks: %s", history_info["matured_block_sizes"])

    y = model_df[LABEL_COL].to_numpy(dtype=int)
    ids = model_df["id"].astype(str).to_numpy()
    X = build_features(model_df)
    if history_from_test:
        X = X.drop(columns=list(TIME_VARYING_FEATURES))

    no_history = np.zeros(n_history, dtype=bool)
    no_train = np.zeros(len(train_df), dtype=bool)
    if history_masks is None:
        history_fit = no_history
        history_cal = no_history
        history_eval = no_history
    else:
        history_fit = history_masks["fit"] & history_matured
        history_cal = history_masks["calibration"] & history_matured
        history_eval = history_masks["evaluation"]
    fit_mask = np.concatenate([split["fit"], history_fit])
    cal_mask = np.concatenate([split["calibration"], history_cal])
    # Headline metrics stay on train rows so they compare with runs without history.
    eval_mask = np.concatenate([split["evaluation"], no_history])
    history_eval_mask = np.concatenate([no_train, history_eval]) if history_masks else None

    support_in_eval = None
    if test_df is not None:
        recency_cap = float(build_features(test_df)[RECENCY_FEATURE].max())
        split["t1_recency_cap"] = recency_cap
        support_in_eval = X.loc[eval_mask, RECENCY_FEATURE].le(recency_cap).to_numpy()
        LOG.info(
            "T+1 support slice: %d of %d evaluation rows with %s <= %.0f",
            int(support_in_eval.sum()), int(eval_mask.sum()), RECENCY_FEATURE, recency_cap,
        )
    mix_positions = None
    mix_groups = None
    row_sample_positions = None
    row_sample_groups = None
    queue_construction = None
    new_device_share = float(is_new.mean()) if history_from_test else None
    if support_in_eval is not None and history_eval_mask is not None and new_device_share is not None:
        known_pos = np.flatnonzero(eval_mask)[support_in_eval]
        new_pos = np.flatnonzero(history_eval_mask)
        if known_pos.size and new_pos.size:
            snapshot_times = model_df["data16"].to_numpy(dtype=float)
            unique_new_pos = select_latest_state_per_id(new_pos, ids, snapshot_times)
            target_new = int(round(known_pos.size * new_device_share / (1.0 - new_device_share)))
            if unique_new_pos.size < target_new:
                LOG.warning(
                    "Only %d unique new devices are available for the T+1 queue; target is %d. "
                    "Duplicates will not be created.",
                    unique_new_pos.size, target_new,
                )
            mix_positions = sample_share_mix(
                known_pos, unique_new_pos, new_share=new_device_share, seed=seed, ids=ids,
                require_unique_ids=True,
            )
            mix_groups = np.where(history_eval_mask[mix_positions], "new", "known")
            unique_composition = assert_unique_device_queue(ids[mix_positions], mix_groups)
            row_sample_positions = sample_share_mix(
                known_pos, new_pos, new_share=new_device_share, seed=seed, ids=ids,
            )
            row_sample_groups = np.where(history_eval_mask[row_sample_positions], "new", "known")
            row_sample_composition = queue_composition(ids[row_sample_positions], row_sample_groups)
            queue_construction = {
                "main_scenario": "unique_device_last_state",
                "state_rule": QUEUE_STATE_RULE,
                "target_new_share": float(new_device_share),
                "target_new_devices": int(target_new),
                "available_unique_new_devices": int(unique_new_pos.size),
                "insufficient_unique_new_devices": bool(unique_new_pos.size < target_new),
                "evaluation_history_rows": int(new_pos.size),
                "evaluation_history_devices": int(pd.Series(ids[new_pos]).nunique()),
                "unique_device_queue": unique_composition,
                "row_sample_queue": row_sample_composition,
                "sampling_seed": int(seed),
                "sampling_rule": (
                    "without replacement after ordering candidate indices by device id; "
                    "unique-device queue requires one row per id; row-sample diagnostic "
                    "may repeat ids"
                ),
            }
            LOG.info(
                "T+1 unique-device queue: %d rows / %d ids (%d known, %d new)",
                unique_composition["rows"], unique_composition["unique_ids"],
                unique_composition["known_unique_ids"], unique_composition["new_unique_ids"],
            )
            LOG.info(
                "T+1 row-sample diagnostic queue: %d rows / %d ids (%d new rows, %d unique new ids)",
                row_sample_composition["rows"], row_sample_composition["unique_ids"],
                row_sample_composition["new_rows"], row_sample_composition["new_unique_ids"],
            )
    LOG.info("Loaded %d train rows; positive rate=%.4f", len(train_df), float(train_df[LABEL_COL].mean()))
    split["class_rates"] = {
        name: float(y[mask].mean())
        for name, mask in (("fit", fit_mask), ("calibration", cal_mask), ("evaluation", eval_mask))
    }
    split["sizes"] = {
        name: int(mask.sum())
        for name, mask in (("fit", fit_mask), ("calibration", cal_mask), ("evaluation", eval_mask))
    }
    LOG.info("Split sizes: %s", split["sizes"])
    LOG.info("Split positive rates: %s", split["class_rates"])
    LOG.info("Feature matrix: %d rows x %d columns", X.shape[0], X.shape[1])

    def _fit_and_score(name: str, frame: pd.DataFrame) -> tuple[object, object | None, dict, dict]:
        LOG.info("Training candidate: %s (%d columns)", name, frame.shape[1])
        model = make_candidate(
            name, frame, seed=seed,
            catboost_iterations=catboost_iterations,
            catboost_depth=catboost_depth,
            catboost_verbose=catboost_verbose,
        )
        fit_model(model, name, frame.loc[fit_mask], y[fit_mask])
        raw_cal = predict_raw_probability(model, frame.loc[cal_mask])
        calibrator = None if name == "dummy_prior" else fit_monotonic_calibrator(raw_cal, y[cal_mask])
        raw_eval = predict_raw_probability(model, frame.loc[eval_mask])
        score_eval = apply_calibrator(calibrator, raw_eval)
        metrics = ranking_metrics(
            y[eval_mask], raw_eval, ids[eval_mask], calibrated_probabilities=score_eval,
        )
        metrics["calibrated"] = calibrator is not None
        if support_in_eval is not None:
            y_support = y[eval_mask][support_in_eval]
            if np.unique(y_support).size == 2:
                metrics["t1_support_slice"] = ranking_metrics(
                    y_support, raw_eval[support_in_eval], ids[eval_mask][support_in_eval],
                    calibrated_probabilities=score_eval[support_in_eval],
                )
            else:
                LOG.warning("T+1 support slice has a single class; slice metrics skipped")
        raw_history = None
        raw_mix = None
        raw_mix_row_sample = None
        if history_eval_mask is not None:
            raw_history = predict_raw_probability(model, frame.loc[history_eval_mask])
            metrics[HISTORY_SLICE] = ranking_metrics(
                y[history_eval_mask], raw_history, ids[history_eval_mask],
                calibrated_probabilities=apply_calibrator(calibrator, raw_history),
            )
            LOG.info(
                "%s new-device history: PR-AUC=%.4f ROC-AUC=%.4f Precision@10%%=%.4f",
                name, metrics[HISTORY_SLICE]["pr_auc"], metrics[HISTORY_SLICE]["roc_auc"],
                metrics[HISTORY_SLICE]["top_k"]["10%"]["precision_at_k"],
            )

        def _score_mix(positions: np.ndarray, groups: np.ndarray) -> np.ndarray:
            raw_scores = np.empty(len(positions), dtype=float)
            known_mix = groups == "known"
            eval_lookup = {int(pos): i for i, pos in enumerate(np.flatnonzero(eval_mask))}
            history_lookup = {int(pos): i for i, pos in enumerate(np.flatnonzero(history_eval_mask))}
            for i, pos in enumerate(positions):
                if known_mix[i]:
                    raw_scores[i] = raw_eval[eval_lookup[int(pos)]]
                else:
                    raw_scores[i] = raw_history[history_lookup[int(pos)]]
            return raw_scores

        def _store_mix_metrics(metric_key: str, positions: np.ndarray, groups: np.ndarray, raw_scores: np.ndarray) -> None:
            score_mix = apply_calibrator(calibrator, raw_scores)
            if np.unique(y[positions]).size != 2:
                return
            metrics[metric_key] = ranking_metrics(
                y[positions], raw_scores, ids[positions], calibrated_probabilities=score_mix,
            )
            metrics[metric_key]["queue_groups"] = queue_group_breakdown(
                y[positions], raw_scores, ids[positions], groups, alert_rate=0.10,
            )
            metrics[metric_key]["queue_composition"] = queue_composition(ids[positions], groups)
            LOG.info(
                "%s %s: PR-AUC=%.4f Precision@10%%=%.4f Recall@10%%=%.4f",
                name, metric_key, metrics[metric_key]["pr_auc"],
                metrics[metric_key]["top_k"]["10%"]["precision_at_k"],
                metrics[metric_key]["top_k"]["10%"]["recall_at_k"],
            )

        if mix_positions is not None:
            raw_mix = _score_mix(mix_positions, mix_groups)
            _store_mix_metrics(GLOBAL_QUEUE, mix_positions, mix_groups, raw_mix)
        if row_sample_positions is not None:
            raw_mix_row_sample = _score_mix(row_sample_positions, row_sample_groups)
            _store_mix_metrics(GLOBAL_QUEUE_ROW_SAMPLE, row_sample_positions, row_sample_groups, raw_mix_row_sample)
        LOG.info(
            "%s metrics: PR-AUC=%.4f ROC-AUC=%.4f Precision@10%%=%.4f",
            name, metrics["pr_auc"], metrics["roc_auc"], metrics["top_k"]["10%"]["precision_at_k"],
        )
        scores = {
            "evaluation": raw_eval,
            "history": raw_history,
            "mix": raw_mix,
            "mix_row_sample": raw_mix_row_sample,
            "support": raw_eval[support_in_eval] if support_in_eval is not None else None,
        }
        return model, calibrator, metrics, scores

    comparison: dict[str, dict] = {}
    candidate_models: dict[str, object] = {}
    candidate_calibrators: dict[str, object | None] = {}
    candidate_scores: dict[str, dict] = {}
    for name in MODEL_NAMES:
        model, calibrator, metrics, scores = _fit_and_score(name, X)
        candidate_models[name] = model
        candidate_calibrators[name] = calibrator
        candidate_scores[name] = scores
        comparison[name] = metrics

    champion = choose_champion(comparison, new_device_share)
    LOG.info("Selected champion: %s (basis: %s)", champion, selection_basis(comparison, new_device_share))

    # Candidate selection uses evaluation metrics, so the reported score has
    # selection optimism; use rolling/nested validation for production.
    if final_fit == "fit_block":
        final_model = candidate_models[champion]
        final_calibrator = candidate_calibrators[champion]
        final_fit_mask = fit_mask
    else:
        # The oldest devices sit in the latest blocks; a fit-block model never
        # sees ages above its maximum, which T+1 exceeds for a large share.
        # Calibration rows stay out of the final fit so risk_score is not in-sample.
        holdout_mask = cal_mask.copy()
        if history is not None and history_masks is not None:
            cal_history_ids = set(history.loc[history_masks["calibration"], "id"].astype(str))
            holdout_mask[len(train_df):] |= history["id"].astype(str).isin(cal_history_ids).to_numpy()
        final_fit_mask = ~holdout_mask
        LOG.info("Refitting champion %s on %d rows, holding out calibration", champion, int(final_fit_mask.sum()))
        final_model = make_candidate(
            champion, X, seed=seed,
            catboost_iterations=catboost_iterations,
            catboost_depth=catboost_depth,
            catboost_verbose=catboost_verbose,
        )
        fit_model(final_model, champion, X.loc[final_fit_mask], y[final_fit_mask])
        final_calibrator = None
        if champion != "dummy_prior":
            final_calibrator = fit_monotonic_calibrator(
                predict_raw_probability(final_model, X.loc[cal_mask]), y[cal_mask],
            )
            LOG.info("Calibrated champion on the held-out calibration block")
    final_calibration_info = {
        "method": "isotonic" if final_calibrator is not None else "none",
        "calibration_rows": int(cal_mask.sum()),
        "calibrated": final_calibrator is not None,
        "final_fit": final_fit,
        "final_fit_rows": int(final_fit_mask.sum()),
        "evaluation_block_used_for_fit_or_calibration": final_fit != "fit_block",
        "calibration_in_sample": False,
        "calibrator_fit_on_final_model": True,
        "metrics_refer_to_fit_block_model": True,
    }

    # Ablations are always CatBoost on the same masks. They answer two questions
    # the comparison table cannot: does the clock inflate the score, and how
    # much is left after device_age is removed. Deltas are versus the CatBoost
    # row above, not versus the shipped champion.
    ablation_results: list[dict] = []
    if run_ablations:
        catboost_precision = comparison["catboost"]["top_k"]["10%"]["precision_at_k"]
        catboost_pr = comparison["catboost"]["pr_auc"]
        absolute_time_frame = build_features(model_df, include_absolute_time=True)
        if history_from_test:
            absolute_time_frame = absolute_time_frame.drop(columns=list(TIME_VARYING_FEATURES))
        variants: list[tuple[str, pd.DataFrame, str]] = [
            (
                "catboost_with_absolute_time",
                absolute_time_frame,
                "snapshot_time,power_on_time,data17,data17_negative,snapshot_reference",
            ),
            (
                "catboost_without_device_age",
                X.drop(columns=["device_age", "device_age_negative"]),
                "device_age,device_age_negative",
            ),
        ]
        if "add1" in X.columns:
            variants.append((
                "catboost_without_add1",
                X.drop(columns=["add1", "add1_signed_log", "add1_is_zero"]),
                "add1,add1_signed_log,add1_is_zero",
            ))
        for experiment, frame, changed in variants:
            _, _, ablation_metrics, _ = _fit_and_score("catboost", frame)
            ablation_results.append({
                "experiment": experiment,
                "changed_features": changed,
                "feature_count": int(frame.shape[1]),
                "roc_auc": ablation_metrics["roc_auc"],
                "pr_auc": ablation_metrics["pr_auc"],
                "delta_pr_auc_vs_full": ablation_metrics["pr_auc"] - catboost_pr,
                "precision_at_10": ablation_metrics["top_k"]["10%"]["precision_at_k"],
                "recall_at_10": ablation_metrics["top_k"]["10%"]["recall_at_k"],
                "delta_precision_at_10_vs_full": (
                    ablation_metrics["top_k"]["10%"]["precision_at_k"] - catboost_precision
                ),
            })

    reference = build_drift_reference(train_df)
    model_path = Path(model_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "artifact_version": 1,
        "model": final_model,
        "model_name": champion,
        "calibrator": final_calibrator,
        "feature_names": list(X.columns),
        "categorical_features": list(X.select_dtypes(include=["object", "category", "string"]).columns),
        "default_alert_rate": float(alert_rate),
        "training_ids": frozenset(train_df["id"].astype(str).tolist()),
        "drift_reference": reference,
        "validation": {
            "scheme": split["scheme"],
            "sizes": split["sizes"],
            "class_rates": split["class_rates"],
            "first_cut": split["first_cut"],
            "second_cut": split["second_cut"],
            "time_column": split.get("time_column", split["scheme"]),
            "candidate_metrics": comparison,
            "feature_ablation": ablation_results,
            "champion": champion,
        },
        "metadata": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": int(seed),
            "rows": int(len(train_df)),
            "history_rows": int(n_history),
            "positive_rate": float(y.mean()),
            "feature_count": int(X.shape[1]),
            "include_absolute_time": False,
            "history_from_test": history_info,
            "selection_rule": SELECTION_RULE,
            "final_fit_rows": int(final_fit_mask.sum()),
            "calibration_rows": int(cal_mask.sum()),
            "evaluation_rows": int(eval_mask.sum()),
            "embargo_rows": int(split.get("embargo_rows", 0)),
            "final_calibration": final_calibration_info,
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "sklearn_version": sklearn.__version__,
            "history_max_gap": T1_MAX_GAP,
            "history_min_events": MIN_EVENTS,
            "label_horizon": LABEL_HORIZON,
        },
    }
    joblib.dump(artifact, model_path, compress=3)

    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    if champion == "catboost":
        importance = pd.DataFrame({
            "feature": list(X.columns),
            "importance": final_model.get_feature_importance(),
        }).sort_values("importance", ascending=False)
        importance.to_csv(reports_path / "feature_importance.csv", index=False)
    elif champion == "logistic_regression":
        pipeline = final_model
        names = pipeline.named_steps["preprocessor"].get_feature_names_out()
        coefficients = pipeline.named_steps["classifier"].coef_[0]
        importance = pd.DataFrame({"feature": names, "coefficient": coefficients})
        importance["abs_coefficient"] = importance["coefficient"].abs()
        importance.sort_values("abs_coefficient", ascending=False).to_csv(reports_path / "feature_importance.csv", index=False)
    elif champion == "device_age_rule":
        pd.DataFrame({"feature": ["device_age"], "note": ["score is a monotone function of device_age"]}).to_csv(
            reports_path / "feature_importance.csv", index=False
        )

    extras = {
        "train_block_sizes": train_block_sizes,
        "fit_provenance": _fit_provenance(
            train_block_sizes=train_block_sizes,
            history=history,
            history_masks=history_masks,
            final_fit=final_fit,
            final_fit_rows=int(final_fit_mask.sum()),
            train_rows=len(train_df),
        ),
        "model_stability": _model_stability(
            y=y,
            ids=ids,
            eval_mask=eval_mask,
            support_in_eval=support_in_eval,
            history_eval_mask=history_eval_mask,
            mix_positions=mix_positions,
            candidate_scores=candidate_scores,
            seed=seed,
            row_sample_positions=row_sample_positions,
        ),
        "queue_policies": _queue_policies(
            y=y,
            ids=ids,
            mix_positions=mix_positions,
            mix_groups=mix_groups,
            candidate_scores=candidate_scores,
        ),
        "queue_construction": queue_construction,
        "experiment_config": {
            "seed": int(seed),
            "history_seed": int(seed),
            "sampling_seed": int(seed),
            "alert_rate": float(alert_rate),
            "validation_scheme": validation_scheme,
            "final_fit": final_fit,
            "history_from_test": bool(history_from_test),
            "label_horizon": LABEL_HORIZON,
            "history_max_gap": T1_MAX_GAP,
            "history_min_events": MIN_EVENTS,
            "history_gap_rule": "uniform integer in 1..max_gap after the anchor event",
            "queue_state_rule": QUEUE_STATE_RULE,
            "catboost_iterations": int(catboost_iterations),
            "catboost_depth": int(catboost_depth),
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "sklearn_version": sklearn.__version__,
        },
    }
    _write_training_report(
        reports_path, comparison, split, champion, final_calibration_info, ablation_results, history_info, extras,
    )
    _write_json(reports_path / "training_input_diagnostics.json", train_diag.__dict__)

    result = {
        "model_path": str(model_path),
        "champion": champion,
        "selection_basis": selection_basis(comparison, new_device_share),
        "history_from_test": history_info,
        "fit_provenance": extras["fit_provenance"],
        "model_stability": extras["model_stability"],
        "queue_policies": extras["queue_policies"],
        "queue_construction": extras["queue_construction"],
        "positive_rate": float(y.mean()),
        "comparison": comparison,
        "feature_ablation": ablation_results,
        "validation_scheme": split["scheme"],
        "split_sizes": split["sizes"],
        "split_positive_rates": split["class_rates"],
    }

    if test_df is not None:
        snapshot_comparison = compare_snapshots(train_df, test_df)
        drift = diagnose_inference_drift(test_df, reference, artifact["training_ids"])
        _write_json(reports_path / "snapshot_comparison.json", snapshot_comparison)
        _write_json(reports_path / "test_drift.json", drift)
        _write_json(reports_path / "test_input_diagnostics.json", test_diag.__dict__)
        result["snapshot_comparison"] = snapshot_comparison
        result["test_drift"] = drift

    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train and compare device risk models")
    parser.add_argument("--train", required=True, help="Path to train_binar.csv")
    parser.add_argument("--test", default=None, help="Optional T+1 snapshot for feature-only drift audit")
    parser.add_argument("--model-out", default="models/device_risk_model.joblib")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--validation-scheme", choices=["temporal_data16", "temporal_reference", "stratified"], default="temporal_data16")
    parser.add_argument("--sanity-scheme", choices=["temporal_data16", "temporal_reference", "stratified"], default=None, help="Optional second scheme. Metrics only; the shipped model stays the primary one.")
    parser.add_argument("--alert-rate", type=float, default=DEFAULT_ALERT_RATE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--catboost-iterations", type=int, default=200)
    parser.add_argument("--catboost-depth", type=int, default=6)
    parser.add_argument("--catboost-verbose", type=int, default=50, help="CatBoost log period. 0 is silent.")
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument(
        "--final-fit", choices=FINAL_FIT_SCOPES, default="fit_block",
        help="Rows for the saved model: the fit block (as evaluated) or all training rows after selection.",
    )
    parser.add_argument(
        "--history-from-test", action="store_true",
        help="Add labeled past states of new T+1 devices replayed from --test features (test label is never read).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    LOG.info("Full-snapshot training. Run this in a terminal; CatBoost on ~300k rows takes a while.")
    result = run_training(
        args.train, args.model_out, test_path=args.test,
        validation_scheme=args.validation_scheme, seed=args.seed,
        alert_rate=args.alert_rate, catboost_iterations=args.catboost_iterations,
        catboost_depth=args.catboost_depth, catboost_verbose=args.catboost_verbose,
        reports_dir=args.reports_dir, run_ablations=not args.skip_ablations,
        final_fit=args.final_fit, history_from_test=args.history_from_test,
    )
    if args.sanity_scheme:
        sanity_dir = str(Path(args.reports_dir) / args.sanity_scheme)
        sanity_model = str(Path(args.reports_dir) / "_sanity_model.joblib")
        LOG.info("Sanity scheme %s. The shipped model is not replaced.", args.sanity_scheme)
        sanity = run_training(
            args.train, sanity_model, test_path=None,
            validation_scheme=args.sanity_scheme, seed=args.seed,
            alert_rate=args.alert_rate, catboost_iterations=args.catboost_iterations,
            catboost_depth=args.catboost_depth, catboost_verbose=args.catboost_verbose,
            reports_dir=sanity_dir, run_ablations=False,
        )
        Path(sanity_model).unlink(missing_ok=True)
        result["sanity_scheme"] = args.sanity_scheme
        result["sanity_champion"] = sanity["champion"]
        result["sanity_reports_dir"] = sanity_dir
    champion_metrics = result["comparison"][result["champion"]]
    support_metrics = champion_metrics.get(SUPPORT_SLICE) or {}
    history_metrics = champion_metrics.get(HISTORY_SLICE) or {}
    global_metrics = champion_metrics.get(GLOBAL_QUEUE) or {}
    print(json.dumps({
        "champion": result["champion"],
        "selection_basis": result["selection_basis"],
        "final_fit": args.final_fit,
        "validation_scheme": result["validation_scheme"],
        "precision_at_10": champion_metrics["top_k"]["10%"]["precision_at_k"],
        "pr_auc": champion_metrics["pr_auc"],
        "t1_support_precision_at_10": support_metrics.get("top_k", {}).get("10%", {}).get("precision_at_k"),
        "new_device_history_precision_at_10": history_metrics.get("top_k", {}).get("10%", {}).get("precision_at_k"),
        "new_device_history_pr_auc": history_metrics.get("pr_auc"),
        "t1_global_precision_at_10": global_metrics.get("top_k", {}).get("10%", {}).get("precision_at_k"),
        "t1_global_recall_at_10": global_metrics.get("top_k", {}).get("10%", {}).get("recall_at_k"),
        "model_path": result["model_path"],
        "reports_dir": args.reports_dir,
        "sanity_scheme": result.get("sanity_scheme"),
        "sanity_champion": result.get("sanity_champion"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
