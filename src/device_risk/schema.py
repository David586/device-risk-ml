"""Shared schema and business defaults."""
from __future__ import annotations

ID_COL = "id"
LABEL_COL = "label"
DATA_COLS = [f"data{i}" for i in range(1, 19)]
EVENT_COLS = [f"data{i}" for i in range(1, 16)]
FLAG_COLS = [f"flag{i}" for i in range(1, 20)]
ADD_COLS = ["add1", "add2"]
NUMERIC_RAW_COLS = DATA_COLS + ADD_COLS + FLAG_COLS
REQUIRED_FEATURE_COLS = [ID_COL, *DATA_COLS, *FLAG_COLS, *ADD_COLS]
SNAPSHOT_TIME_COL = "data16"
POWER_ON_TIME_COL = "data18"
DEFAULT_ALERT_RATE = 0.10
DEFAULT_SEED = 42
