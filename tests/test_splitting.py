import numpy as np

from device_risk.history import LABEL_HORIZON
from device_risk.splitting import temporal_three_way_split


def test_temporal_purge_keeps_only_matured_labels(train_frame):
    split = temporal_three_way_split(train_frame, purge_horizon=LABEL_HORIZON)
    time = train_frame["data16"].astype(float)
    eval_start = split["eval_start"]
    assert split["purge_horizon"] == LABEL_HORIZON
    assert split["embargo_rows"] > 0
    assert (time[split["fit"]] + LABEL_HORIZON <= eval_start).all()
    assert (time[split["calibration"]] + LABEL_HORIZON <= eval_start).all()
    assert (time[split["evaluation"]] >= eval_start).all()
    assigned = split["fit"] | split["calibration"] | split["evaluation"]
    assert not np.any(assigned & split["embargo"])
    assert (assigned | split["embargo"]).all()
    assert time[split["fit"]].max() < time[split["calibration"]].min()
    assert time[split["calibration"]].max() < eval_start
    fit_ids = set(train_frame.loc[split["fit"], "id"].astype(str))
    cal_ids = set(train_frame.loc[split["calibration"], "id"].astype(str))
    eval_ids = set(train_frame.loc[split["evaluation"], "id"].astype(str))
    assert fit_ids.isdisjoint(eval_ids)
    assert cal_ids.isdisjoint(eval_ids)


def test_temporal_split_without_purge_covers_every_row(train_frame):
    split = temporal_three_way_split(train_frame, purge_horizon=0)
    assigned = split["fit"] | split["calibration"] | split["evaluation"]
    assert assigned.all()
    assert split["embargo_rows"] == 0
