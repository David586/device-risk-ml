"""Apply the persisted model to a T+1 snapshot and produce a Top-K queue."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .drift import diagnose_inference_drift
from .features import build_features
from .io import read_snapshot_csv
from .metrics import rank_scores, top_k_count
from .models import apply_calibrator, predict_raw_probability
from .schema import DEFAULT_ALERT_RATE, ID_COL
from .validation import ValidationDiagnostics, validate_snapshot

LOG = logging.getLogger("device_risk.predict")


def log_input_warnings(validation_diag: ValidationDiagnostics, drift: dict) -> None:
    """Surface deviations in the log. Predictions are never altered by drift."""
    if validation_diag.data16_before_data18_rows:
        LOG.warning(
            "data16 < data18 in %d rows (%.4f%%); device_age is negative there",
            validation_diag.data16_before_data18_rows, 100 * validation_diag.data16_before_data18_share,
        )
    new_devices = drift.get("new_devices") or {}
    if new_devices.get("new_count"):
        LOG.warning(
            "%d devices (%.2f%%) were not present in the training snapshot",
            new_devices["new_count"], 100 * new_devices["new_share"],
        )
    for col, result in drift.get("unknown_categories", {}).items():
        if result["unknown_count"]:
            LOG.warning(
                "%s: %d rows (%.4f%%) have categories unseen in training",
                col, result["unknown_count"], 100 * result["unknown_share"],
            )
    for col, result in drift.get("numeric_psi", {}).items():
        if result["status"] == "warning":
            LOG.warning(
                "%s: PSI=%.3f vs training; outside training range: %.2f%% below, %.2f%% above",
                col, result["psi"], 100 * result["below_train_min_share"], 100 * result["above_train_max_share"],
            )
    if drift.get("overall_status") != "ok":
        LOG.warning("Overall drift status: %s. risk_score is not a calibrated probability for this batch", drift["overall_status"])


def run_prediction(
    input_path: str,
    model_path: str,
    output_path: str,
    *,
    alert_rate: float | None = None,
    top_k: int | None = None,
) -> dict:
    if alert_rate is not None and top_k is not None:
        raise ValueError("Specify only one of alert_rate or top_k")

    artifact = joblib.load(model_path)
    if artifact.get("artifact_version") != 1:
        raise ValueError("Unsupported or missing model artifact version")

    raw = read_snapshot_csv(input_path, role="predict")
    inference_df, validation_diag = validate_snapshot(raw, role="predict")
    X = build_features(inference_df)
    expected = list(artifact["feature_names"])
    missing = [c for c in expected if c not in X.columns]
    if missing:
        raise ValueError(f"Feature schema mismatch: model artifact expects missing features {missing}")
    X = X[expected]

    raw_score = predict_raw_probability(artifact["model"], X)
    score = apply_calibrator(artifact.get("calibrator"), raw_score)
    ids = inference_df[ID_COL].astype(str).to_numpy()
    # Rank on the raw model score to preserve every ordering distinction;
    # expose the monotonic calibrated value separately as risk_score.
    ranks, _ = rank_scores(raw_score, ids)

    if top_k is not None:
        k = top_k_count(len(inference_df), top_k=top_k)
        policy = {"type": "top_k", "value": int(top_k)}
    else:
        rate = artifact.get("default_alert_rate", DEFAULT_ALERT_RATE) if alert_rate is None else alert_rate
        k = top_k_count(len(inference_df), alert_rate=rate)
        policy = {"type": "alert_rate", "value": float(rate)}
    alert = (ranks <= k).astype("int8")

    predictions = pd.DataFrame({
        ID_COL: ids,
        "risk_score": score,
        "risk_rank": ranks.astype("int64"),
        "alert": alert,
    }).sort_values(["risk_rank", ID_COL], ascending=[True, True], kind="mergesort")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output, index=False)

    drift = diagnose_inference_drift(
        inference_df,
        artifact["drift_reference"],
        artifact.get("training_ids"),
    )
    log_input_warnings(validation_diag, drift)
    diagnostics = {
        "rows": int(len(inference_df)),
        "model": artifact["model_name"],
        "policy": policy,
        "top_k": int(k),
        "alerts": int(alert.sum()),
        "alert_share": float(alert.mean()) if len(alert) else 0.0,
        "score_min": float(score.min()) if len(score) else None,
        "score_median": float(np.median(score)) if len(score) else None,
        "score_max": float(score.max()) if len(score) else None,
        "rank_source": "raw_score_before_isotonic_calibration",
        "validation": validation_diag.__dict__,
        "drift": drift,
    }
    diagnostics_path = output.with_suffix(".diagnostics.json")
    diagnostics_path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    LOG.info("Wrote %d predictions (%d alerts) to %s", len(predictions), k, output)
    return {"predictions_path": str(output), "diagnostics_path": str(diagnostics_path), **diagnostics}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Rank devices by predicted risk")
    parser.add_argument("--input", required=True, help="Path to test_binar.csv / T+1 snapshot")
    parser.add_argument("--model", default="models/device_risk_model.joblib")
    parser.add_argument("--out", default="reports/predictions.csv")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--alert-rate", type=float, default=None, help="Maximum share of devices to alert")
    budget.add_argument("--top-k", type=int, default=None, help="Maximum number of alerts")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = run_prediction(args.input, args.model, args.out, alert_rate=args.alert_rate, top_k=args.top_k)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
