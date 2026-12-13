"""
Root-cause hints.

When the detector raises an alarm, we also want to say WHY. Every fault type
has a "signature" (which sensors move and in which direction). We compare the
current deviation pattern with each signature using cosine similarity - the
closest signature is the most probable cause.
"""
import numpy as np

from .config import FAULTS, SENSORS, SENSOR_LABELS, SIG_VEC


def diagnose(z):
    z = np.asarray(z, dtype=float)
    norm_z = np.linalg.norm(z) + 1e-9
    sims = {}
    for name in FAULTS:
        v = SIG_VEC[name]
        sims[name] = float(z @ v / (norm_z * np.linalg.norm(v)))
    ranked = sorted(sims.items(), key=lambda kv: kv[1], reverse=True)
    top = [(k, max(s, 0.0)) for k, s in ranked[:3]]
    dev_order = np.argsort(-np.abs(z))
    deviations = [
        (SENSORS[i], float(z[i])) for i in dev_order if abs(z[i]) >= 1.5
    ][:3]
    best, conf = top[0]
    return dict(
        cause=best,
        cause_label=FAULTS[best]["label"],
        confidence=conf,
        action=FAULTS[best]["action"],
        ranked=top,
        deviations=deviations,
        deviation_text=", ".join(
            f"{SENSOR_LABELS[s].split(' (')[0]} {'↑' if d > 0 else '↓'} {abs(d):.1f}σ"
            for s, d in deviations
        ) or "no single sensor stands out",
    )
