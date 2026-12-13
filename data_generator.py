"""Synthetic industrial sensor data with realistic degradation before failures.

Swap this module for a real dataset loader (e.g. NASA C-MAPSS, CWRU bearings)
as long as the returned DataFrame has the same columns.
"""
import numpy as np
import pandas as pd

SENSORS = ["temperature", "vibration", "pressure", "rpm", "current"]
HORIZON = 48          # label = 1 if failure occurs within this many steps
DEGRADE_WINDOW = 150  # steps over which a machine degrades before failing
RUL_CAP = 300


def generate_equipment_data(n_equipment: int = 5, n_steps: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    t = np.arange(n_steps)

    for eq in range(1, n_equipment + 1):
        temp = 70 + rng.normal(0, 1.5, n_steps)
        vib = 2.0 + rng.normal(0, 0.15, n_steps)
        pres = 100 + rng.normal(0, 2.0, n_steps)
        rpm = 1500 + rng.normal(0, 20.0, n_steps)
        cur = 12 + rng.normal(0, 0.4, n_steps)

        fail_steps = [int(n_steps * f + rng.integers(-60, 60)) for f in (0.25, 0.55, 0.85)]
        rul = np.full(n_steps, RUL_CAP, dtype=float)

        for f in fail_steps:
            ramp = np.clip((t - (f - DEGRADE_WINDOW)) / DEGRADE_WINDOW, 0, 1)
            ramp[t > f] = 0  # maintenance resets the machine after failure
            temp += 25 * ramp ** 1.5
            vib += 3.0 * ramp ** 2
            pres -= 12 * ramp
            rpm -= 120 * ramp
            cur += 4 * ramp ** 1.5
            before = t <= f
            rul[before] = np.minimum(rul[before], f - t[before])

        label = ((rul > 0) & (rul <= HORIZON)).astype(int)
        frames.append(pd.DataFrame({
            "equipment_id": eq, "step": t,
            "temperature": temp, "vibration": vib, "pressure": pres, "rpm": rpm, "current": cur,
            "rul": np.minimum(rul, RUL_CAP), "failure_soon": label,
        }))
    return pd.concat(frames, ignore_index=True)
