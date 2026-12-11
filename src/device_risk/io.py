"""Data loading helpers. Inference loading deliberately never reads `label`."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

from .schema import LABEL_COL


def read_snapshot_csv(path: str | Path, *, role: str) -> pd.DataFrame:
    """Read a snapshot and discard CSV index columns.

    For role='predict', `label` is excluded in the usecols passed to pandas. This
    prevents accidental target access, not merely downstream feature leakage.
    """
    if role not in {"train", "predict", "audit"}:
        raise ValueError("role must be one of: train, predict, audit")

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    header = pd.read_csv(path, nrows=0).columns.tolist()
    clean_columns = [c for c in header if not c.startswith("Unnamed:")]
    if role in {"predict", "audit"}:
        clean_columns = [c for c in clean_columns if c != LABEL_COL]
    if not clean_columns:
        raise ValueError(f"No usable columns in {path}")

    return pd.read_csv(path, usecols=clean_columns, low_memory=False)
