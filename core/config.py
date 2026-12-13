"""
Central configuration for TextileGuard AI.

Everything that describes the "factory" lives here: machines, sensors,
normal operating values and the fault types we can simulate.
Change this file to adapt the project to another factory.
"""
import numpy as np

APP_NAME = "TextileGuard AI"
PLANT_NAME = "Demo Textile Mill (Simulated Plant)"

SENSORS = ["temperature", "vibration", "pressure", "rpm", "motor_current"]
SENSOR_LABELS = {
    "temperature": "Temperature (°C)",
    "vibration": "Vibration (mm/s)",
    "pressure": "Pressure (bar)",
    "rpm": "Speed (RPM)",
    "motor_current": "Motor Current (A)",
}

# Normal mean value of each sensor for every machine, in SENSORS order.
MACHINES = {
    "Loom-01": dict(type="Air-Jet Loom",         mean=[58.0, 2.4, 6.0, 650.0, 11.0]),
    "Loom-02": dict(type="Air-Jet Loom",         mean=[60.0, 2.6, 6.0, 640.0, 11.5]),
    "Spin-01": dict(type="Ring Spinning Frame",  mean=[52.0, 1.8, 4.5, 1450.0, 18.0]),
    "Card-01": dict(type="Carding Machine",      mean=[64.0, 3.1, 5.0, 820.0, 22.0]),
    "Dye-01":  dict(type="Dyeing Machine",       mean=[72.0, 1.5, 3.5, 90.0, 15.0]),
    "Comp-01": dict(type="Air Compressor",       mean=[78.0, 3.5, 8.0, 1780.0, 30.0]),
}

# Natural spread (standard deviation) of each sensor as a fraction of its mean.
STD_FRACTION = np.array([0.025, 0.08, 0.03, 0.015, 0.04])

MEANS = {m: np.array(v["mean"], dtype=float) for m, v in MACHINES.items()}
STDS = {m: MEANS[m] * STD_FRACTION for m in MACHINES}

# Fault library. "shifts" = how many standard deviations each sensor moves
# when the fault is at full severity (severity = 1.0).
FAULTS = {
    "bearing_wear": dict(
        label="Bearing Wear",
        shifts=dict(vibration=9, temperature=4, motor_current=1.5),
        action="Inspect and lubricate or replace the bearing. Schedule within 24 hours.",
        downtime_hours=6,
    ),
    "overheating": dict(
        label="Motor Overheating",
        shifts=dict(temperature=10, motor_current=2.5, vibration=1),
        action="Check cooling fan and ventilation, clean air filters, reduce load immediately.",
        downtime_hours=4,
    ),
    "motor_overload": dict(
        label="Motor Overload",
        shifts=dict(motor_current=9, temperature=4, rpm=-4),
        action="Reduce production load, check for jammed material and inspect motor windings.",
        downtime_hours=5,
    ),
    "belt_slip": dict(
        label="Drive Belt Slip",
        shifts=dict(rpm=-9, motor_current=-3, vibration=2.5),
        action="Check belt tension and wear, re-tension or replace the drive belt.",
        downtime_hours=3,
    ),
    "pressure_leak": dict(
        label="Air / Pressure Leak",
        shifts=dict(pressure=-9, rpm=-1, motor_current=1.5),
        action="Inspect pipes, valves and fittings for leakage. Use soap test on joints.",
        downtime_hours=3,
    ),
    "rotor_imbalance": dict(
        label="Rotor Imbalance",
        shifts=dict(vibration=7, rpm=-2, temperature=1.5),
        action="Stop machine safely, check rotor balance and mounting bolts, re-balance.",
        downtime_hours=8,
    ),
}

SIG_VEC = {
    name: np.array([f["shifts"].get(s, 0.0) for s in SENSORS], dtype=float)
    for name, f in FAULTS.items()
}
SIG_VEC["none"] = np.zeros(len(SENSORS))

FAULT_LABEL = {k: v["label"] for k, v in FAULTS.items()}
FAULT_LABEL["none"] = "Normal"
