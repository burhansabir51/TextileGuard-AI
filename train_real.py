"""
Train on the REAL pump dataset from the command line:  python train_real.py
Put sensor.csv inside the 'data' folder first.
"""
import os

import joblib

from core.models import evaluate
from core.real_data import BUNDLE_PATH, DATA_PATH, build_real_bundle, lead_times

if not os.path.exists(DATA_PATH):
    raise SystemExit("data/sensor.csv not found. Download it from Kaggle (Pump Sensor Data).")
b = build_real_bundle()
meta = b["meta"]
te = (meta["part"] == "test").values
y = meta["y"].values
res, scores = evaluate(b["engine"], {k: v[te] for k, v in b["raw_all"].items()}, y[te], 0.99)
print(f"\nTest readings: {te.sum():,} | abnormal: {int(y[te].sum()):,}\n")
print(f"{'Model':<24}{'Accuracy':>9}{'Precision':>10}{'Recall':>9}{'F1':>8}{'AUC':>8}")
for k, v in res.items():
    print(f"{k:<24}{v['accuracy']:>9.3f}{v['precision']:>10.3f}{v['recall']:>9.3f}{v['f1']:>8.3f}{v['auc']:>8.3f}")
sc = b["engine"].normalize(b["raw_all"], 0.99)["Ensemble"]
lt = lead_times(sc, meta, 360)
print(f"\nBROKEN events with an early alarm (6 h window): {sum(r['alarm_before_failure'] for r in lt)} of {len(lt)}")
os.makedirs("artifacts", exist_ok=True)
joblib.dump(b, BUNDLE_PATH)
print("Saved to", BUNDLE_PATH)
