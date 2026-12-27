"""Event-level metrics and the technician-capacity inspection simulation."""
import numpy as np
import pandas as pd

from . import config


def alert_points(frame, score, threshold, cooldown=config.COOLDOWN_HOURS):
    """Debounced alerts: at most one per machine per cooldown of operating hours."""
    f = frame.assign(score=score)
    f = f[f["score"] >= threshold]
    keep, last = [], {}
    for idx, mid, seg, oh in zip(f.index, f["machine_id"], f["segment"], f["operating_hours"]):
        key = (mid, seg)
        if key not in last or oh - last[key] >= cooldown:
            keep.append(idx)
            last[key] = oh
    return f.loc[keep]


def fault_events(frame):
    return frame[(frame["hours_to_fault"] == 0)][["machine_id", "segment"]]


def event_metrics(full, alerts, horizon=config.HORIZON_HOURS):
    """full must include the fault rows of the evaluation period."""
    events = list(map(tuple, fault_events(full).to_numpy()))
    lead = {}
    true_alerts = false_alerts = censored = 0
    for r in alerts.itertuples():
        key = (r.machine_id, r.segment)
        if pd.notna(r.hours_to_fault) and r.hours_to_fault <= horizon:
            true_alerts += 1
            lead[key] = max(lead.get(key, 0), r.hours_to_fault)
        elif r.usable:
            false_alerts += 1
        else:
            censored += 1
    days = max(1, full["timestamp"].dt.normalize().nunique())
    caught = [e for e in events if e in lead]
    n = len(events)
    recall = len(caught) / n if n else 0.0
    # 95% Wilson interval: with few events the uncertainty is wide
    z = 1.96
    if n:
        centre = (recall + z * z / (2 * n)) / (1 + z * z / n)
        half = z * np.sqrt(recall * (1 - recall) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        lo, hi = max(0, centre - half), min(1, centre + half)
    else:
        lo, hi = 0.0, 1.0
    precision = true_alerts / max(1, true_alerts + false_alerts)
    return {"events": n, "events_caught": len(caught), "event_recall": round(recall, 3),
            "recall_low": round(float(lo), 3), "recall_high": round(float(hi), 3),
            "alerts": int(len(alerts)), "false_alarms": false_alerts, "unresolved_alerts": censored,
            "alert_precision": round(precision, 3),
            "false_alarms_per_day": round(false_alerts / days, 3),
            "median_lead_hours": float(np.median(list(lead.values()))) if lead else 0.0,
            "days": int(days)}


def schedule(full, alerts, tech_hours=config.TECH_HOURS_PER_DAY, hours_each=config.HOURS_PER_INSPECTION,
             catch_rate=config.INSPECTION_CATCH_RATE, cost_inspection=config.COST_INSPECTION,
             cost_failure=config.COST_FAILURE, horizon=config.HORIZON_HOURS, seed=7):
    """Each day inspect the highest-risk alerts that fit in the technician hours."""
    capacity = int(tech_hours // hours_each)
    rng = np.random.default_rng(seed)
    luck = {idx: rng.random() for idx in alerts.index}   # same draws for every capacity
    rows, prevented = [], set()
    for day, group in alerts.groupby(alerts["timestamp"].dt.normalize(), sort=True):
        slot = 0
        for r in group.sort_values("score", ascending=False).itertuples():
            key = (r.machine_id, r.segment)
            if key in prevented:
                continue
            done = slot < capacity
            slot += int(done)
            real = bool(pd.notna(r.hours_to_fault) and r.hours_to_fault <= horizon)
            found = done and real and luck[r.Index] < catch_rate
            if found:
                prevented.add(key)
            rows.append({"date": day.strftime("%Y-%m-%d"), "machine_id": r.machine_id,
                         "risk": round(float(r.score), 3),
                         "status": "Inspect" if done else "Deferred: no capacity",
                         "outcome": ("Fault found" if found else "Fault present, not found" if done and real
                                     else "No fault seen" if done else "Not inspected")})
    events = set(map(tuple, fault_events(full).to_numpy()))
    inspections = sum(r["status"] == "Inspect" for r in rows)
    missed = len(events - prevented)
    return {"capacity_per_day": capacity, "inspections": inspections,
            "deferred": sum(r["status"] != "Inspect" for r in rows),
            "events": len(events), "caught": len(events & prevented), "missed": missed,
            "cost": round(inspections * cost_inspection + missed * cost_failure, 2),
            "cost_no_inspection": round(len(events) * cost_failure, 2), "rows": rows}
