"""
Anomaly detection models.

Three UNSUPERVISED models learn what "normal" looks like (they only see
healthy data while training). Anything far from normal gets a high score.

  1. Isolation Forest      - anomalies are easy to isolate with random splits
  2. One-Class SVM         - draws a boundary around the normal data
  3. Local Outlier Factor  - compares local density with the neighbours

Every model has its own score scale, so we normalise each one with a
validation set of normal data:   n = (score - median) / (threshold - median)
After this, n > 1 means "anomaly" for every model, and the Ensemble is the
average of the three normalised scores.
"""
import time

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

from .config import FAULTS
from .data_generator import df_to_z, generate_history

MODEL_NAMES = ["Isolation Forest", "One-Class SVM", "Local Outlier Factor"]
ALL_MODELS = MODEL_NAMES + ["Ensemble"]


def health_from_score(n):
    """Convert normalised anomaly score to a 0-100 health percentage."""
    n = np.clip(np.asarray(n, dtype=float), 0, None)
    return 100.0 * np.exp(-0.693 * n**2)  # n = 1 (alarm threshold) -> 50 %


class AnomalyEngine:
    def __init__(self, seed=42, lof_neighbors=40):
        self.seed = seed
        self.lof_neighbors = lof_neighbors
        self.models = {}
        self.fit_seconds = {}
        self.val_raw = None
        self._ref_cache = {}

    # ------------------------------------------------------------------ fit
    def fit(self, z_train, z_val):
        rng = np.random.default_rng(self.seed)
        t = time.time()
        self.models["Isolation Forest"] = IsolationForest(
            n_estimators=250, random_state=self.seed).fit(z_train)
        self.fit_seconds["Isolation Forest"] = time.time() - t

        sub = rng.choice(len(z_train), size=min(3500, len(z_train)), replace=False)
        t = time.time()
        self.models["One-Class SVM"] = OneClassSVM(
            kernel="rbf", gamma="scale", nu=0.02).fit(z_train[sub])
        self.fit_seconds["One-Class SVM"] = time.time() - t

        t = time.time()
        self.models["Local Outlier Factor"] = LocalOutlierFactor(
            n_neighbors=self.lof_neighbors, novelty=True).fit(z_train[sub])
        self.fit_seconds["Local Outlier Factor"] = time.time() - t

        self.val_raw = self.raw_scores(z_val)  # used only to calibrate thresholds
        self._ref_cache = {}
        return self

    # --------------------------------------------------------------- scoring
    def raw_scores(self, z):
        m = self.models
        return {
            "Isolation Forest": -m["Isolation Forest"].score_samples(z),
            "One-Class SVM": -m["One-Class SVM"].decision_function(z),
            "Local Outlier Factor": -m["Local Outlier Factor"].score_samples(z),
        }

    def _ref(self, q):
        q = round(float(q), 4)
        if q not in self._ref_cache:
            ref, norm_val = {}, []
            for k in MODEL_NAMES:
                v = self.val_raw[k]
                med, thr = float(np.median(v)), float(np.quantile(v, q))
                ref[k] = (med, max(thr - med, 1e-9))
                norm_val.append((v - med) / ref[k][1])
            ens = np.mean(norm_val, axis=0)
            med, thr = float(np.median(ens)), float(np.quantile(ens, q))
            ref["Ensemble"] = (med, max(thr - med, 1e-9))
            self._ref_cache[q] = ref
        return self._ref_cache[q]

    def normalize(self, raw, q=0.99):
        ref = self._ref(q)
        out = {k: (raw[k] - ref[k][0]) / ref[k][1] for k in MODEL_NAMES}
        ens = np.mean([out[k] for k in MODEL_NAMES], axis=0)
        out["Ensemble"] = (ens - ref["Ensemble"][0]) / ref["Ensemble"][1]
        return out

    def score(self, z, q=0.99):
        return self.normalize(self.raw_scores(z), q)


# ------------------------------------------------------------------ evaluation
def evaluate(engine, raw_test, y_true, q=0.99):
    scores = engine.normalize(raw_test, q)
    results = {}
    for name in ALL_MODELS:
        s = scores[name]
        pred = (s > 1).astype(int)
        fpr, tpr, _ = roc_curve(y_true, s)
        results[name] = dict(
            accuracy=accuracy_score(y_true, pred),
            precision=precision_score(y_true, pred, zero_division=0),
            recall=recall_score(y_true, pred, zero_division=0),
            f1=f1_score(y_true, pred, zero_division=0),
            auc=roc_auc_score(y_true, s),
            cm=confusion_matrix(y_true, pred, labels=[0, 1]),
            fpr=fpr, tpr=tpr,
            train_seconds=engine.fit_seconds.get(name, sum(engine.fit_seconds.values())),
        )
    return results, scores


def recall_by_fault(test_df, flags):
    rows = []
    for f, info in FAULTS.items():
        mask = ((test_df["fault"] == f) & (test_df["is_anomaly"] == 1)).values
        if mask.sum():
            rows.append(dict(fault=info["label"], samples=int(mask.sum()),
                             recall=float(flags[mask].mean())))
    return rows


def sensitivity_sweep(engine, raw_test, y_true, grid=None):
    grid = grid if grid is not None else [0.95, 0.97, 0.98, 0.99, 0.995, 0.999]
    rows = []
    for q in grid:
        pred = (engine.normalize(raw_test, q)["Ensemble"] > 1).astype(int)
        rows.append(dict(percentile=q,
                         precision=precision_score(y_true, pred, zero_division=0),
                         recall=recall_score(y_true, pred, zero_division=0),
                         f1=f1_score(y_true, pred, zero_division=0)))
    return rows


# ---------------------------------------------------------------------- build
def build_bundle():
    """Train everything from scratch. Takes roughly 10-20 seconds."""
    train = generate_history(days=14, seed=1, with_faults=False)
    val = generate_history(days=7, seed=2, with_faults=False)
    test = generate_history(days=7, seed=3, with_faults=True)
    engine = AnomalyEngine().fit(df_to_z(train), df_to_z(val))
    raw_test = engine.raw_scores(df_to_z(test))
    return dict(engine=engine, test=test, raw_test=raw_test, n_train=len(train))
