"""
Train the models from the command line and print the comparison table.
Prints the model comparison table:   python train_models.py
"""
import os

import joblib

from core.models import build_bundle, evaluate, recall_by_fault

b = build_bundle()
y = b["test"]["is_anomaly"].values
res, scores = evaluate(b["engine"], b["raw_test"], y, 0.99)
print(f"\nTraining rows: {b['n_train']:,} | Test rows: {len(b['test']):,} | Fault rows: {int(y.sum()):,}\n")
print(f"{'Model':<24}{'Precision':>10}{'Recall':>9}{'F1':>8}{'AUC':>8}{'Train(s)':>10}")
for k, v in res.items():
    print(f"{k:<24}{v['precision']:>10.3f}{v['recall']:>9.3f}{v['f1']:>8.3f}{v['auc']:>8.3f}{v['train_seconds']:>10.2f}")
print("\nDetection rate by fault type (Ensemble):")
for r in recall_by_fault(b["test"], (scores["Ensemble"] > 1).astype(int)):
    print(f"  {r['fault']:<22} {100 * r['recall']:5.1f}%   ({r['samples']} readings)")
os.makedirs("artifacts", exist_ok=True)
joblib.dump(b, os.path.join("artifacts", "bundle.joblib"))
print("\nSaved trained models to artifacts/bundle.joblib")
