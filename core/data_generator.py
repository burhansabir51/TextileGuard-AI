"""
Synthetic sensor data for the textile mill.

Why synthetic? A real factory will not share its data with a student, so we
simulate it. Normal readings share a common "load" factor (when the machine
works harder, temperature and current rise together), so sensors are
correlated just like in real life. Faults are added on top as gradual drifts.
"""
import numpy as np
import pandas as pd

from .config import FAULTS, MACHINES, MEANS, SENSORS, SIG_VEC, STDS

# How strongly each sensor follows the common machine load.
LOADINGS = np.array([0.5, 0.3, 0.0, -0.3, 0.7])
_MEAN_DF = pd.DataFrame(MEANS, index=SENSORS).T
_STD_DF = pd.DataFrame(STDS, index=SENSORS).T


def normal_z(rng, n, idx):
    """Normal behaviour in z-score space (relative to the machine's own baseline)."""
    idx = np.asarray(idx, dtype=float)
    load = 0.8 * rng.standard_normal(n) + 0.7 * np.sin(2 * np.pi * idx / 288.0)
    eps = rng.standard_normal((n, len(SENSORS)))
    return LOADINGS[None, :] * load[:, None] + np.sqrt(1 - LOADINGS**2)[None, :] * eps


def z_to_values(machine, z):
    return MEANS[machine] + STDS[machine] * z


def df_to_z(df, machine_col="machine"):
    """Convert raw sensor values to z-scores using each machine's own baseline."""
    mean = _MEAN_DF.loc[df[machine_col].values].values
    std = _STD_DF.loc[df[machine_col].values].values
    return (df[SENSORS].values.astype(float) - mean) / std


def generate_history(days=7, step_min=5, seed=0, with_faults=True, faults_per_day=0.8):
    """Generate `days` of data for every machine. Returns one tidy DataFrame."""
    rng = np.random.default_rng(seed)
    n = days * 24 * 60 // step_min
    end = pd.Timestamp.now().floor(f"{step_min}min")
    times = pd.date_range(end=end, periods=n, freq=f"{step_min}min")
    fault_names = list(FAULTS)
    frames = []
    for m, info in MACHINES.items():
        z = normal_z(rng, n, np.arange(n))
        sev = np.zeros(n)
        fault = np.array(["none"] * n, dtype=object)
        if with_faults:
            for _ in range(rng.poisson(faults_per_day * days)):
                dur = int(rng.integers(14, 50))
                s0 = int(rng.integers(0, n - dur))
                if sev[s0:s0 + dur].any():
                    continue
                sev[s0:s0 + dur] = np.linspace(0.2, 1.0, dur)  # slow degradation
                fault[s0:s0 + dur] = rng.choice(fault_names)
        z = z + sev[:, None] * np.stack([SIG_VEC[f] for f in fault])
        vals = MEANS[m] + STDS[m] * z
        df = pd.DataFrame(vals, columns=SENSORS)
        df.insert(0, "machine_type", info["type"])
        df.insert(0, "machine", m)
        df.insert(0, "timestamp", times)
        df["fault"] = fault
        df["severity"] = sev
        df["is_anomaly"] = (sev >= 0.4).astype(int)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
