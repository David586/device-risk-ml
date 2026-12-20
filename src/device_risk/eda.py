"""Reproducible feature-only EDA for train and T+1 snapshots."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from .drift import build_drift_reference, compare_snapshots, diagnose_inference_drift
from .io import read_snapshot_csv
from .schema import ADD_COLS, DATA_COLS, EVENT_COLS, FLAG_COLS, ID_COL, LABEL_COL
from .validation import validate_snapshot


def _quantiles(series: pd.Series) -> dict:
    x = pd.to_numeric(series, errors="coerce")
    return {str(k): (None if pd.isna(v) else float(v)) for k, v in x.quantile([0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0]).items()}



def inspect_csv_source(path: str) -> dict:
    header = pd.read_csv(path, nrows=0).columns.tolist()
    index_cols = [col for col in header if col.startswith("Unnamed:")]
    result = {
        "source_column_count": int(len(header)),
        "test_label_column_present": LABEL_COL in header,
        "export_index_columns": index_cols,
    }
    for col in index_cols:
        values = pd.read_csv(path, usecols=[col])[col]
        result["export_index"] = {
            "column": col,
            "row_count": int(len(values)),
            "is_sequential_zero_based": bool(values.reset_index(drop=True).equals(pd.Series(np.arange(len(values)), name=col))),
            "is_unique": bool(values.is_unique),
            "minimum": int(values.min()) if len(values) else None,
            "maximum": int(values.max()) if len(values) else None,
        }
    return result


def profile_snapshot(df: pd.DataFrame, *, include_target: bool = False) -> dict:
    result = {
        "rows": int(len(df)),
        "feature_columns": int(len([c for c in df.columns if c != LABEL_COL])),
        "missing_cells_excluding_label": int(df.drop(columns=[LABEL_COL], errors="ignore").isna().sum().sum()),
        "duplicate_ids": int(df[ID_COL].duplicated().sum()),
        "unique_ids": int(df[ID_COL].nunique()),
        "data16": _quantiles(df["data16"]),
        "data18": _quantiles(df["data18"]),
        "device_age": _quantiles(df["data16"] - df["data18"]),
        "event_zero_share": {c: float(df[c].eq(0).mean()) for c in EVENT_COLS},
        "event_future_rows": int(((df[EVENT_COLS].to_numpy(dtype=float) >= df["data16"].to_numpy(dtype=float)[:, None]) & (df[EVENT_COLS].to_numpy(dtype=float) > 0)).any(axis=1).sum()),
        "flags": {
            c: {
                "n_unique": int(df[c].nunique(dropna=True)),
                "zero_share": float(df[c].eq(0).mean()),
                "top_values": {str(k): int(v) for k, v in df[c].value_counts(dropna=False).head(10).items()},
            }
            for c in FLAG_COLS
        },
        "numeric": {
            c: {
                "n_unique": int(df[c].nunique()),
                "zero_share": float(df[c].eq(0).mean()),
                "negative_count": int(df[c].lt(0).sum()),
                "quantiles": _quantiles(df[c]),
            }
            for c in ADD_COLS + ["data17"]
        },
        "data16_plus_data17": _quantiles(df["data16"] + df["data17"]),
        "data16_plus_data17_unique": int((df["data16"] + df["data17"]).nunique()),
    }
    event_max = df[EVENT_COLS].replace(0, np.nan).max(axis=1)
    has_event = event_max.notna()
    formula_match = (df.loc[has_event, "data17"] == (df.loc[has_event, "data16"] - event_max[has_event]))
    result["data17_formula_check"] = {
        "rows_with_any_event": int(has_event.sum()),
        "rows_matching_data16_minus_latest_event": int(formula_match.sum()),
        "match_share": float(formula_match.mean()) if len(formula_match) else None,
        "negative_count": int(df["data17"].lt(0).sum()),
    }
    if include_target and LABEL_COL in df.columns:
        target = df[LABEL_COL]
        result["target"] = {
            "positive_count": int(target.sum()),
            "negative_count": int((target == 0).sum()),
            "positive_rate": float(target.mean()),
        }
    return result



def _target_rate_by_bins(values: pd.Series, target: pd.Series, bins: int = 10) -> list[dict]:
    try:
        bucket = pd.qcut(values, q=bins, duplicates="drop")
        grouped = pd.DataFrame({"bucket": bucket.astype(str), "target": target}).groupby("bucket", observed=True)["target"]
        return [{"bucket": str(key), "count": int(len(group)), "positive_rate": float(group.mean())}
                for key, group in grouped]
    except (ValueError, TypeError):
        return []


def target_analysis(df: pd.DataFrame) -> dict:
    y = df[LABEL_COL].astype(int)
    event_count = (df[EVENT_COLS].fillna(0) > 0).sum(axis=1)
    device_age = df["data16"].astype(float) - df["data18"].astype(float)
    numeric = {
        "data16": df["data16"],
        "data17": df["data17"],
        "device_age": device_age,
        "event_count": event_count,
        "add1": df["add1"],
        "add2": df["add2"],
    }
    correlations = {}
    for name, values in numeric.items():
        joined = pd.DataFrame({"x": pd.to_numeric(values, errors="coerce"), "y": y}).dropna()
        corr = joined["x"].corr(joined["y"], method="spearman") if len(joined) > 2 else np.nan
        correlations[name] = None if pd.isna(corr) else float(corr)

    categorical_rates = {}
    for col in ["flag1", "flag2", "flag3", "flag4", "flag5", "flag17", "flag18", "flag19"]:
        grouped = pd.DataFrame({"category": df[col].astype("string").fillna("__MISSING__"), "target": y}).groupby("category")["target"]
        rows = [{"category": str(key), "count": int(len(group)), "positive_rate": float(group.mean())}
                for key, group in grouped if len(group) >= 100]
        categorical_rates[col] = sorted(rows, key=lambda row: row["count"], reverse=True)[:20]

    return {
        "spearman_with_label": correlations,
        "positive_rate_by_data16_decile": _target_rate_by_bins(df["data16"], y),
        "positive_rate_by_device_age_decile": _target_rate_by_bins(device_age, y),
        "positive_rate_by_add1_decile": _target_rate_by_bins(np.sign(df["add1"]) * np.log1p(np.abs(df["add1"])), y),
        "positive_rate_by_event_count": [
            {"event_count": int(key), "count": int(len(group)), "positive_rate": float(group.mean())}
            for key, group in pd.DataFrame({"event_count": event_count, "target": y}).groupby("event_count")["target"]
        ],
        "positive_rate_by_category": categorical_rates,
    }

def _write_markdown(report: dict, path: Path) -> None:
    test = report["test"]
    export_index = report["test_source"].get("export_index", {})
    lines = [
        "# Воспроизводимый аудит данных",
        "",
        "## Срез test / T+1 (только признаки; `label` не загружался)",
        "",
        f"- Колонок в исходном файле: **{report['test_source']['source_column_count']}**; колонка `label` физически есть: **{report['test_source']['test_label_column_present']}** (не загружалась).",
        f"- Индекс экспорта: `{export_index.get('column', 'нет')}`; последовательный с нуля: **{export_index.get('is_sequential_zero_based', 'н/д')}**; отброшен до анализа.",
        f"- Строк: **{test['rows']:,}**",
        f"- Признаковых колонок после удаления индекса CSV и `label`: **{test['feature_columns'] - 1}** (39 кандидатов в предикторы, без `id`)",
        f"- Пропусков в анализируемых колонках: **{test['missing_cells_excluding_label']:,}**",
        f"- Дублей `id`: **{test['duplicate_ids']:,}**",
        f"- Уникальных `id`: **{test['unique_ids']:,}**",
        "",
        "### Поля времени",
        "",
        f"- `data16`, мин / медиана / макс: {test['data16']['0.0']} / {test['data16']['0.5']} / {test['data16']['1.0']}",
        f"- `data18`, мин / медиана / макс: {test['data18']['0.0']} / {test['data18']['0.5']} / {test['data18']['1.0']}",
        f"- `data16 - data18`, мин / медиана / макс: {test['device_age']['0.0']} / {test['device_age']['0.5']} / {test['device_age']['1.0']}",
        f"- Строк, где хотя бы одна метка события равна `data16` или позже: {test['event_future_rows']}",
        f"- Отрицательных значений `data17`: {test['numeric']['data17']['negative_count']:,} ({test['numeric']['data17']['negative_count'] / test['rows']:.3%}).",
        f"- Доля совпадений формулы `data17 = data16 - max(data1..data15)`: {test['data17_formula_check']['match_share']:.6%}",
        f"- `data16 + data17`, мин / медиана / макс: {test['data16_plus_data17']['0.0']} / {test['data16_plus_data17']['0.5']} / {test['data16_plus_data17']['1.0']}",
        f"- Уникальных значений `data16 + data17`: {test['data16_plus_data17_unique']:,}",
        "",
        "### Наблюдения по категориям и числам",
        "",
        f"- `flag18`: {test['flags']['flag18']['n_unique']:,} уникальных значений; доля нулей {test['flags']['flag18']['zero_share']:.3%}.",
        f"- Уникальных значений у `flag13`, `flag14`, `flag16`: {test['flags']['flag13']['n_unique']}, {test['flags']['flag14']['n_unique']}, {test['flags']['flag16']['n_unique']}.",
        f"- `add1`: доля нулей {test['numeric']['add1']['zero_share']:.3%}; медиана {test['numeric']['add1']['quantiles']['0.5']}; 95-й перцентиль {test['numeric']['add1']['quantiles']['0.95']}; максимум {test['numeric']['add1']['quantiles']['1.0']}.",
        f"- `add2`: {test['numeric']['add2']['n_unique']:,} уникальных значений; медиана {test['numeric']['add2']['quantiles']['0.5']}; 95-й перцентиль {test['numeric']['add2']['quantiles']['0.95']}; минимум {test['numeric']['add2']['quantiles']['0.0']}; максимум {test['numeric']['add2']['quantiles']['1.0']}.",
        "- Редкие категории: у `flag6`, `flag7`, `flag8`, `flag9`, `flag10`, `flag11`, `flag12` и `flag15` очень низкая доля ненулевых значений; точные частоты лежат в `eda_report.json`.",
        "",
        "## Что аудит показывает и чего не показывает",
        "",
        "В файле test есть колонка `label`, но этот аудит исключает её уже при чтении CSV. Статистик целевой переменной по срезу T+1 здесь нет.",
        "На T+1 поле `data17` не равно `data16` минус последнее событие (доля совпадений — в разделе про время выше). Узкий диапазон `data16 + data17` на T+1 сравнивается с train ниже, если файл train был доступен.",
        "",
    ]
    if "train" in report:
        target = report["train"].get("target", {})
        comparison = report.get("snapshot_comparison", {})
        lines += [
            "## Срез train и целевая переменная",
            "",
            f"- Строк в train: **{report['train']['rows']:,}**.",
            f"- Положительных меток: **{target.get('positive_count', 'н/д'):,}** ({target.get('positive_rate', 0):.3%}).",
            f"- Отрицательных меток: **{target.get('negative_count', 'н/д'):,}**.",
            f"- Общих `id` с test: **{comparison.get('shared_id_count', 'н/д'):,}**.",
            f"- Новых `id` в test: **{comparison.get('new_test_id_count', 'н/д'):,}** ({comparison.get('new_test_id_share', 0):.3%}).",
            "",
            "### Связь признаков с целевой переменной",
            "",
            "Корреляции Спирмена ниже — разведочные ассоциации, а не эффекты. Доли по категориям в `eda_report.json` оставлены только для уровней, у которых не меньше 100 строк train.",
            "",
        ]
        spearman = report.get("target_analysis", {}).get("spearman_with_label", {})
        if spearman:
            lines += ["| Признак | Spearman с `label` |", "|---|---:|"]
            for name, value in spearman.items():
                shown = "н/д" if value is None else f"{value:.4f}"
                lines.append(f"| {name} | {shown} |")
            lines.append("")
        delta16 = comparison.get("shared_device_data16_delta", {})
        delta18 = comparison.get("shared_device_data18_delta", {})
        if delta16:
            lines += [
                f"- Общих устройств, у которых `data16` сдвинулся вперёд: {delta16.get('positive_count')}; назад: {delta16.get('negative_count')}; без изменений: {delta16.get('zero_count')}.",
                f"- Дельта `data16`, мин / медиана / макс: {delta16.get('min')} / {delta16.get('median')} / {delta16.get('max')}.",
            ]
        if delta18:
            lines.append(
                f"- `data18` без изменений на общих устройствах: {delta18.get('unchanged_count')} из {delta18.get('count')}."
            )
        train_ref = comparison.get("train_data16_plus_data17")
        test_ref = comparison.get("test_data16_plus_data17")
        if train_ref and test_ref:
            lines += [
                f"- Train, `data16 + data17`: минимум {train_ref['min']}, медиана {train_ref['median']}, максимум {train_ref['max']}, уникальных значений {train_ref['nunique']}.",
                f"- Test, `data16 + data17`: минимум {test_ref['min']}, медиана {test_ref['median']}, максимум {test_ref['max']}, уникальных значений {test_ref['nunique']}.",
            ]
        lines += [
            "",
            "### Сдвиг распределений train → test",
            "",
            "Числовой PSI и доли незнакомых категорий сохранены в разделе `test_drift` файла `eda_report.json`. PSI — сигнал предупреждения, а не повод автоматически преобразовывать или выбрасывать признак.",
        ]
    else:
        lines += [
            "## Разбор train ещё не выполнен",
            "",
            "CSV обучения не было в момент генерации этого аудита. Поэтому распространённость целевой переменной, её связи с признаками, временная валидация, сравнение бейзлайнов и моделей, калибровка и выбор чемпиона не посчитаны. Запустите `device-risk-ml` с `train_binar.csv`, чтобы получить эти результаты.",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_eda(test_path: str, train_path: str | None, reports_dir: str) -> dict:
    test_raw = read_snapshot_csv(test_path, role="audit")
    test_df, test_diag = validate_snapshot(test_raw, role="audit")
    report = {
        "test_source": inspect_csv_source(test_path),
        "test": profile_snapshot(test_df),
        "test_validation": test_diag.__dict__,
    }
    if train_path:
        train_raw = read_snapshot_csv(train_path, role="train")
        train_df, train_diag = validate_snapshot(train_raw, role="train")
        report["train"] = profile_snapshot(train_df, include_target=True)
        report["target_analysis"] = target_analysis(train_df)
        report["train_validation"] = train_diag.__dict__
        report["snapshot_comparison"] = compare_snapshots(train_df, test_df)
        ref = build_drift_reference(train_df)
        report["test_drift"] = diagnose_inference_drift(test_df, ref, set(train_df[ID_COL].astype(str)))
    out = Path(reports_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eda_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    _write_markdown(report, out / "test_data_audit.md")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Audit train and T+1 features without reading test label")
    parser.add_argument("--test", required=True)
    parser.add_argument("--train", default=None)
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args(argv)
    result = run_eda(args.test, args.train, args.reports_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
