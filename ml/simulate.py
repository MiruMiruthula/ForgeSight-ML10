"""Synthetic workshop sensor simulator. Every generation rule is written down here
(and summarised in data/DATA_MANIFEST.md), as SRS section 05 requires.

Rules
1. Each machine runs a variable shift each day; one row = one operating hour.
2. After any maintenance a component gets a new random life (Weibull, shape 2.4).
3. About 80% of faults are "gradual": vibration and temperature drift upwards over
   the last 20-60 operating hours. The rest are "sudden" with no warning.
4. Some healthy periods contain temporary vibration spikes (false-alarm traps).
5. Maintenance (after a fault, or planned) resets drift and gives a new sensor offset.
6. Sensors drop out at random (single values and short bursts).
"""
import numpy as np
import pandas as pd

from . import config

COLUMNS = ["machine_id", "timestamp", "operating_hours", "temperature", "vibration",
           "load", "maintenance_event", "fault_date", "censoring_flag"]


def simulate(n_machines=config.N_MACHINES, n_days=config.N_DAYS, seed=config.SEED,
             start="2025-09-01"):
    rng = np.random.default_rng(seed)
    frames = []
    days = pd.date_range(start, periods=n_days, freq="D")
    for m in range(n_machines):
        base_vib, base_temp = rng.uniform(1.6, 2.6), rng.uniform(44, 54)

        def new_part():
            life = max(60.0, rng.weibull(2.4) * 340)
            gradual = rng.random() < 0.8
            return life, gradual, rng.uniform(20, 60), rng.normal(0, 0.15), rng.normal(0, 1.2)

        life, gradual, warn, v_off, t_off = new_part()
        age, op_hours, spike_left = 0.0, float(rng.integers(100, 900)), 0
        planned_every = rng.uniform(420, 620)
        rows = []
        for day in days:
            if day.dayofweek == 6:
                continue
            shift = int(rng.integers(5, 13))
            load_day = rng.uniform(0.35, 0.9)
            for h in range(shift):
                ts = day + pd.Timedelta(hours=8 + h)
                age += 1
                op_hours += 1
                load = float(np.clip(load_day + rng.normal(0, 0.08), 0.1, 1.0))
                wear = 0.0
                if gradual and age > life - warn:
                    wear = ((age - (life - warn)) / warn) ** 1.4
                if spike_left == 0 and rng.random() < 0.0025:
                    spike_left = int(rng.integers(3, 10))
                spike = 0.0
                if spike_left:
                    spike_left -= 1
                    spike = 0.9
                vib = base_vib + v_off + 0.9 * load + 2.4 * wear + spike + rng.normal(0, 0.22)
                temp = base_temp + t_off + 16 * load + 11 * wear + rng.normal(0, 1.4)
                event, fault = "none", pd.NaT
                if age >= life:
                    event, fault = "corrective", ts
                elif age >= planned_every:
                    event = "preventive"
                rows.append((f"M{m + 1:02d}", ts, op_hours, round(temp, 2), round(vib, 3),
                             round(load, 3), event, fault, 0))
                if event != "none":
                    life, gradual, warn, v_off, t_off = new_part()
                    age, spike_left = 0.0, 0
                    break  # machine is down for the rest of the shift
        df = pd.DataFrame(rows, columns=COLUMNS)
        df.loc[df.index[-1], "censoring_flag"] = 1
        for col in ("temperature", "vibration", "load"):
            df.loc[rng.random(len(df)) < 0.015, col] = np.nan
            for s in rng.integers(0, len(df) - 12, size=6):
                df.loc[s:s + int(rng.integers(3, 10)), col] = np.nan
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
