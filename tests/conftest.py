from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from device_risk.schema import DATA_COLS, FLAG_COLS


def make_snapshot(n: int = 600, *, seed: int = 17, include_label: bool = True, id_prefix: str = "device") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        d16 = 20000 + i * 3
        d18 = d16 - int(rng.integers(1000, 8000))
        row = {"Unnamed: 0": i, "id": f"{id_prefix}_{i:06d}"}
        for j in range(1, 16):
            present = rng.random() < (0.65 if j in (1, 2, 7) else 0.12)
            row[f"data{j}"] = d16 - int(rng.integers(1, 2500)) if present else 0
        row["data16"] = d16
        row["data17"] = int(rng.integers(0, 1000))
        row["data18"] = d18
        for j in range(1, 20):
            if j == 18:
                row[f"flag{j}"] = int(rng.integers(0, 25))
            elif j == 19:
                row[f"flag{j}"] = int(rng.integers(3, 10))
            else:
                row[f"flag{j}"] = int(rng.integers(0, 3))
        add1 = float(rng.lognormal(mean=8, sigma=1)) if rng.random() < 0.5 else 0.0
        row["add1"] = add1
        row["add2"] = float(rng.normal(5000, 700))
        if include_label:
            # A noisy but learnable signal; classes occur throughout time.
            signal = (row["data1"] > 0) * 0.8 + (row["data7"] > 0) * 0.5 + np.log1p(add1) / 30
            probability = 1 / (1 + np.exp(-(signal - 0.8)))
            row["label"] = int(rng.random() < probability)
        rows.append(row)
    df = pd.DataFrame(rows)
    # Guarantee both classes in each chronological segment for stable test splits.
    if include_label:
        labels = (np.arange(n) % 3 == 0).astype(int)
        df["label"] = labels
    return df


@pytest.fixture
def train_frame():
    return make_snapshot(600, include_label=True)


@pytest.fixture
def inference_frame():
    df = make_snapshot(80, seed=91, include_label=False, id_prefix="new_device")
    df["flag18"] = 99999  # all unseen by the small training snapshot
    df["label"] = np.arange(len(df)) % 2  # must never affect inference
    return df
