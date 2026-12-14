"""Anomaly scoring for vehicle components.

Combines a rolling z-score per signal with an IsolationForest trained per component family.
"""
from collections import defaultdict, deque
import numpy as np
from sklearn.ensemble import IsolationForest

WINDOW = 3600  # one hour of 1 Hz data

COMPONENT_SIGNALS = {
    "12v_battery": ["battery_voltage"],
    "brakes": ["brake_pressure_bar"],
    "powertrain": ["coolant_temp_c", "engine_rpm"],
}

RECOMMENDATIONS = {
    "12v_battery": "Test and replace 12V battery at next visit",
    "brakes": "Inspect brake pressure sensor and lines",
    "powertrain": "Run powertrain diagnostics; check cooling circuit",
}


class ComponentScorer:
    def __init__(self):
        self.buffers = defaultdict(lambda: deque(maxlen=WINDOW))
        self.models = {c: IsolationForest(n_estimators=100, contamination=0.01, random_state=7)
                       for c in COMPONENT_SIGNALS}
        self.fitted = set()

    def update(self, vin: str, msg: dict) -> list[tuple[str, float]]:
        self.buffers[vin].append(msg)
        out = []
        for comp, signals in COMPONENT_SIGNALS.items():
            arr = np.array([[m[s] for s in signals] for m in self.buffers[vin]])
            if len(arr) < 300:
                continue
            z = np.abs((arr[-1] - arr.mean(axis=0)) / (arr.std(axis=0) + 1e-6)).max()
            iso = 0.0
            if comp in self.fitted:
                iso = float(-self.models[comp].score_samples(arr[-1:].reshape(1, -1))[0])
            score = min(1.0, 0.6 * min(z / 6, 1.0) + 0.4 * iso)
            out.append((comp, score))
        return out

    def fit(self, comp: str, history: np.ndarray):
        self.models[comp].fit(history)
        self.fitted.add(comp)


def failure_window(score: float) -> tuple[int, int]:
    if score > 0.9:
        return (5, 12)
    if score > 0.75:
        return (9, 21)
    return (21, 45)
