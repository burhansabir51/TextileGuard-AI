"""
REAL sensor data: water-pump dataset from Kaggle (nphantawee/pump-sensor-data).

220,320 readings, one per minute (Apr-Aug 2018), 52 sensors, and a label:
NORMAL / RECOVERING / BROKEN.  Only 7 readings are BROKEN, but each failure is
followed by a long RECOVERING period where the pump is not working properly.

How we use it (same idea as the simulated plant):
  * "anomaly" = the pump is NOT in the NORMAL state (BROKEN or RECOVERING)
  * the 3 models train on NORMAL readings only (unsupervised)
  * data is split in whole days (blocks of 1440 minutes): 60% train, 20% validation, 20% test
  * the validation days (normal only) calibrate the alarm threshold
"""
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .models import AnomalyEngine

DATA_PATH = os.path.join("data", "sensor.csv")
BUNDLE_PATH = os.path.join("artifacts", "real_bundle.joblib")
DROP_SENSORS = ["sensor_15", "sensor_50"]   # 100 % and 35 % missing values
BLOCK = 1440                                # one day of 1-minute readings


def load_pump(path=DATA_PATH):
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    sensors = [c for c in df.columns if c.startswith("sensor_") and c not in DROP_SENSORS]
    x = df[sensors].ffill().bfill()
    x = x.fillna(x.median())           # safety net for columns that start with gaps
    meta = df[["timestamp", "machine_status"]].copy()
    return meta, x, sensors


def build_real_bundle(path=DATA_PATH, seed=0):
    meta, x, sensors = load_pump(path)
    y = (meta["machine_status"] != "NORMAL").astype(int).values
    blk = np.arange(len(meta)) // BLOCK
    days = np.unique(blk)
    rng = np.random.default_rng(seed)
    rng.shuffle(days)
    n = len(days)
    train_days, val_days = days[: int(0.6 * n)], days[int(0.6 * n): int(0.8 * n)]
    part = np.where(np.isin(blk, train_days), "train", np.where(np.isin(blk, val_days), "val", "test"))
    meta["y"], meta["part"] = y, part

    healthy = y == 0
    scaler = StandardScaler().fit(x[(part == "train") & healthy])
    z = np.clip(scaler.transform(x), -10, 10).astype(np.float32)

    engine = AnomalyEngine(lof_neighbors=150).fit(z[(part == "train") & healthy], z[(part == "val") & healthy])
    raw_all = {k: v.astype(np.float32) for k, v in engine.raw_scores(z).items()}

    te = part == "test"
    shift = pd.Series(np.abs(z[te & (y == 1)]).mean(0) - np.abs(z[te & (y == 0)]).mean(0), index=sensors)
    pca_idx = np.sort(rng.choice(len(z), size=6000, replace=False))
    return dict(engine=engine, meta=meta, raw_all=raw_all, sensors=sensors, shift=shift,
                pca_idx=pca_idx, pca_z=z[pca_idx], values=x.astype(np.float32).reset_index(drop=True))


def lead_times(score, meta, window_min=360, streak=3):
    """For every BROKEN event: when did the model first raise a sustained alarm before it?"""
    rows = []
    for b in np.where(meta["machine_status"].values == "BROKEN")[0]:
        lo = max(0, b - window_min)
        seg = score[lo:b] > 1
        first = None
        for i in range(len(seg) - streak + 1):
            if seg[i:i + streak].all():
                first = i
                break
        rows.append(dict(
            event=str(meta["timestamp"].iloc[b]),
            index=int(b),
            alarm_before_failure=first is not None,
            lead_minutes=int(b - (lo + first)) if first is not None else None,
        ))
    return rows
