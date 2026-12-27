"""Score machine traces with the saved model and explain each result."""
import joblib
import numpy as np
import pandas as pd

from . import config, features


def load():
    # only ever loads the file this application wrote itself
    return joblib.load(config.MODEL_DIR / "model.joblib")


def probability(bundle, X):
    s = np.clip(bundle["model"].score(X), 1e-6, 1 - 1e-6)
    p = bundle["calibrator"].predict_proba(np.log(s / (1 - s)).reshape(-1, 1))[:, 1]
    return np.clip(p, 0.01, 0.97)      # never present a forecast as certain


def assess(bundle, built):
    """Latest status of every machine in a built frame."""
    out = []
    meta = bundle["meta"]
    for mid, g in built.groupby("machine_id"):
        row = g.iloc[[-1]]
        event = row["maintenance_event"].iloc[0]
        if event != "none" or pd.notna(row["fault_date"].iloc[0]):
            # the latest record is a fault or service: there is nothing to forecast yet (NFR-01)
            r = row.iloc[0]
            what = "Planned maintenance" if event == "preventive" else "Fault"
            out.append({"machine_id": mid, "time": r["timestamp"].strftime("%Y-%m-%d %H:%M"), "risk": None,
                        "low": None, "high": None, "level": "Serviced", "confidence": "No", "factors": [],
                        "limits": [], "lead": f"{what} recorded. A new forecast needs readings taken after maintenance.",
                        "hours_since_maintenance": 0, "operating_hours": round(float(r["operating_hours"])),
                        "temperature": None, "vibration": None, "load": None})
            continue
        p = float(probability(bundle, row)[0])
        raw_score = float(bundle["model"].score(row)[0])
        spread = [float(m.score(row)[0]) for m in bundle["ensemble"]]
        lo, hi = np.clip(np.percentile(spread, [10, 90]), 0.01, 0.97)
        factors = []
        logit = lambda v: float(np.log(np.clip(v, 1e-9, 1 - 1e-9) / (1 - np.clip(v, 1e-9, 1 - 1e-9))))
        for f in features.FEATURES:
            alt = row.copy()
            alt[f] = bundle["healthy"][f]
            drop = logit(raw_score) - logit(float(bundle["model"].score(alt)[0]))
            if drop > 0.25:
                val = row[f].iloc[0]
                factors.append({"name": features.FACTOR_NAMES[f], "effect": round(drop, 2),
                                "strength": "strong" if drop > 2 else "moderate" if drop > 0.9 else "slight",
                                "value": None if pd.isna(val) else round(float(val), 2)})
        factors.sort(key=lambda x: -x["effect"])
        limits = []
        if mid not in meta["train_machines"]:
            limits.append("This machine was not in the training data, so accuracy for it is unverified.")
        if not (g["maintenance_event"] == "corrective").any():
            limits.append("No failure history for this machine. The score is borrowed from other machines.")
        if row["hours_since_maintenance"].iloc[0] < features.BASELINE_ROWS:
            limits.append("Just after maintenance or start of record: the normal level is still being learned.")
        if row["missing_share8"].iloc[0] > 0.25:
            limits.append("Many sensor readings are missing in the last 8 hours.")
        outside = [features.FACTOR_NAMES[f] for f in features.FEATURES
                   if pd.notna(row[f].iloc[0]) and not bundle["low"][f] <= row[f].iloc[0] <= bundle["high"][f]]
        if outside:
            limits.append("Outside the range seen in training: " + ", ".join(outside[:3]) + ".")
        alert = raw_score >= bundle["threshold"]
        level = "Inspect" if alert else "Watch" if raw_score >= 0.6 * bundle["threshold"] else "Normal"
        confidence = "Low" if limits or hi - lo > 0.25 else "Medium" if hi - lo > 0.10 else "Higher"
        r = row.iloc[0]
        out.append({"machine_id": mid, "time": r["timestamp"].strftime("%Y-%m-%d %H:%M"),
                    "risk": round(p, 3), "low": round(float(min(lo, p)), 3), "high": round(float(max(hi, p)), 3),
                    "level": level, "confidence": confidence, "factors": factors[:4], "limits": limits,
                    "hours_since_maintenance": round(float(r["hours_since_maintenance"])),
                    "operating_hours": round(float(r["operating_hours"])),
                    "temperature": None if pd.isna(r["temperature_now"]) else round(float(r["temperature_now"]), 1),
                    "vibration": None if pd.isna(r["vibration_now"]) else round(float(r["vibration_now"]), 2),
                    "load": None if pd.isna(r["load_now"]) else round(float(r["load_now"]) * 100),
                    "lead": (f"Fault possible within {meta['horizon_hours']} operating hours "
                             f"(typical warning in testing: {meta['median_lead_hours']:.0f} h)")
                            if alert else f"No alert for the next {meta['horizon_hours']} operating hours"})
    out.sort(key=lambda x: -(x["risk"] or 0))
    return out
