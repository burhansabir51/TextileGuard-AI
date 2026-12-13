"""
Live plant simulation.

Every call to tick() creates one new reading for each machine, scores it with
the trained models, updates machine health and opens / closes alerts.
Faults can be injected by hand or randomly (demo mode) and ramp up gradually,
exactly like real wear.
"""
from datetime import datetime

import numpy as np

from .config import FAULTS, MACHINES, SENSORS, SIG_VEC
from .data_generator import normal_z, z_to_values
from .diagnosis import diagnose
from .models import health_from_score

MAX_POINTS = 400        # readings kept per machine for the charts
ALERT_AFTER = 3         # consecutive anomalous readings before an alert opens
RESOLVE_AFTER = 6       # consecutive normal readings before it closes


class LiveSimulator:
    def __init__(self, engine, seed=None):
        self.engine = engine
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.q = 0.99
        self.model = "Ensemble"
        self.auto = False
        self.names = list(MACHINES)
        self.hist = {m: [] for m in self.names}
        self.zhist = {m: [] for m in self.names}
        self.fault = {m: None for m in self.names}
        self.ema = {m: 0.0 for m in self.names}
        self.bad = {m: 0 for m in self.names}
        self.good = {m: 0 for m in self.names}
        self.open_alert = {}
        self.alerts = []
        self.fault_log = []
        self.false_alarms = 0
        for _ in range(80):          # warm-up so charts are not empty
            self.tick()
        self.false_alarms = 0
        self.alerts.clear()
        self.open_alert.clear()

    # -------------------------------------------------------- fault control
    def inject(self, machine, fault_type, auto=False, life=0):
        f = dict(machine=machine, type=fault_type, sev=0.15, age=0, start_t=self.t,
                 detected_t=None, auto=auto, life=life)
        self.fault[machine] = f
        self.fault_log.append(f)

    def repair(self, machine):
        self.fault[machine] = None

    def repair_all(self):
        for m in self.names:
            self.repair(m)

    def _auto_step(self):
        for m in self.names:
            f = self.fault[m]
            if f and f["auto"] and f["age"] > f["life"]:
                self.repair(m)
        active = sum(1 for m in self.names if self.fault[m])
        if active < 2 and self.rng.random() < 0.05:
            idle = [m for m in self.names if not self.fault[m]]
            if idle:
                self.inject(self.rng.choice(idle), self.rng.choice(list(FAULTS)),
                            auto=True, life=int(self.rng.integers(28, 48)))

    # ------------------------------------------------------------------ tick
    def tick(self):
        self.t += 1
        if self.auto:
            self._auto_step()
        Z = np.zeros((len(self.names), len(SENSORS)))
        for i, m in enumerate(self.names):
            z = normal_z(self.rng, 1, [self.t])[0]
            f = self.fault[m]
            if f:
                f["sev"] = min(1.0, f["sev"] + 0.07)
                f["age"] += 1
                z = z + f["sev"] * SIG_VEC[f["type"]]
            Z[i] = z
        S = self.engine.score(Z, self.q)
        chosen = S[self.model]
        now = datetime.now()
        for i, m in enumerate(self.names):
            n = float(chosen[i])
            self.ema[m] = 0.5 * self.ema[m] + 0.5 * n
            f = self.fault[m]
            vals = z_to_values(m, Z[i])
            row = dict(t=self.t, time=now, machine=m,
                       score=n, health=float(health_from_score(self.ema[m])),
                       anomaly=n > 1.0,
                       truth=f["type"] if f else "none",
                       severity=f["sev"] if f else 0.0,
                       **{k: float(v) for k, v in zip(SENSORS, vals)},
                       **{f"score_{k}": float(S[k][i]) for k in S})
            self.hist[m].append(row)
            self.zhist[m].append(Z[i])
            if len(self.hist[m]) > MAX_POINTS:
                self.hist[m].pop(0)
                self.zhist[m].pop(0)
            self._alerts(m, row)

    def _alerts(self, m, row):
        if row["anomaly"]:
            self.bad[m] += 1
            self.good[m] = 0
        else:
            self.good[m] += 1
            self.bad[m] = 0
        alert = self.open_alert.get(m)
        if alert is None and self.bad[m] >= ALERT_AFTER:
            f = self.fault[m]
            alert = dict(id=len(self.alerts) + 1, machine=m, opened=row["time"],
                         closed=None, status="OPEN", level="WARNING", peak_score=row["score"],
                         truth=f["type"] if f else "none", delay=None)
            if f:
                if f["detected_t"] is None:
                    f["detected_t"] = self.t
                alert["delay"] = self.t - f["start_t"]
            else:
                self.false_alarms += 1
            self.alerts.append(alert)
            self.open_alert[m] = alert
        if alert is not None and row["anomaly"]:
            d = diagnose(np.mean(self.zhist[m][-ALERT_AFTER:], axis=0))
            alert.update(cause=d["cause_label"], confidence=d["confidence"],
                         evidence=d["deviation_text"], action=d["action"])
            alert["peak_score"] = max(alert["peak_score"], row["score"])
            if row["health"] < 25:
                alert["level"] = "CRITICAL"
        if alert is not None and self.good[m] >= RESOLVE_AFTER:
            alert["status"] = "RESOLVED"
            alert["closed"] = row["time"]
            del self.open_alert[m]

    # ----------------------------------------------------------------- stats
    def machine_state(self, m):
        last = self.hist[m][-1]
        h = last["health"]
        if m in self.open_alert:
            status = "FAULT" if h < 40 else "ALERT"
        elif self.ema[m] > 0.6:
            status = "WATCH"
        else:
            status = "HEALTHY"
        return dict(health=h, status=status, last=last)

    def stats(self, cost_per_hour=250_000):
        detected = [f for f in self.fault_log if f["detected_t"] is not None]
        delays = [f["detected_t"] - f["start_t"] for f in detected]
        health = [self.hist[m][-1]["health"] for m in self.names]
        return dict(
            avg_health=float(np.mean(health)),
            open_alerts=len(self.open_alert),
            total_alerts=len(self.alerts),
            injected=len(self.fault_log),
            detected=len(detected),
            detection_rate=(len(detected) / len(self.fault_log)) if self.fault_log else None,
            avg_delay=float(np.mean(delays)) if delays else None,
            false_alarms=self.false_alarms,
            hours_saved=sum(FAULTS[f["type"]]["downtime_hours"] for f in detected),
            money_saved=sum(FAULTS[f["type"]]["downtime_hours"] for f in detected) * cost_per_hour,
        )
