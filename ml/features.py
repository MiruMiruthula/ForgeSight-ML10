"""Schema checks, maintenance reset boundaries, features and labels.

NFR-01: every feature uses only the current and earlier rows of the same
maintenance segment. Labels are the only thing that looks forward.
"""
import numpy as np
import pandas as pd

from . import config
from .simulate import COLUMNS

SENSORS = ["temperature", "vibration", "load"]
BASELINE_ROWS = 12
FEATURES = ["hours_since_maintenance", "temperature_now", "vibration_now", "load_now",
            "temperature_mean8", "vibration_mean8", "load_mean8", "vibration_std24",
            "temperature_rise", "vibration_rise", "vibration_trend", "missing_share8"]
FACTOR_NAMES = {
    "hours_since_maintenance": "Hours run since last maintenance",
    "temperature_now": "Current temperature", "vibration_now": "Current vibration",
    "load_now": "Current load", "temperature_mean8": "Temperature, 8-hour average",
    "vibration_mean8": "Vibration, 8-hour average", "load_mean8": "Load, 8-hour average",
    "vibration_std24": "Vibration instability (24 h)",
    "temperature_rise": "Temperature above post-maintenance level",
    "vibration_rise": "Vibration above post-maintenance level",
    "vibration_trend": "Vibration trend (8 h vs 24 h)",
    "missing_share8": "Missing sensor readings",
}


def validate(df):
    """Return a cleaned copy. The caller's raw data is never modified."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    df = df[COLUMNS].copy()
    df["machine_id"] = df["machine_id"].astype(str).str.strip()
    if not df["machine_id"].str.fullmatch(r"[A-Za-z0-9_\-]{1,20}").all():
        raise ValueError("machine_id may only use letters, digits, _ and - (max 20)")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed")
    if df["timestamp"].isna().any():
        raise ValueError("Some timestamps are blank or unreadable")
    df["fault_date"] = pd.to_datetime(df["fault_date"], errors="coerce", format="mixed")
    for col in ["operating_hours"] + SENSORS:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if df["operating_hours"].isna().any():
        raise ValueError("operating_hours must be a number on every row")
    df["maintenance_event"] = df["maintenance_event"].fillna("none").astype(str).str.lower().str.strip()
    df.loc[df["maintenance_event"].isin(["", "0", "nan"]), "maintenance_event"] = "none"
    df["censoring_flag"] = pd.to_numeric(df["censoring_flag"], errors="coerce").fillna(0).astype(int)
    df = df.drop_duplicates(["machine_id", "timestamp"]).sort_values(["machine_id", "timestamp"])
    return df.reset_index(drop=True)


def _segment_features(seg):
    out = pd.DataFrame(index=seg.index)
    out["hours_since_maintenance"] = seg["operating_hours"] - seg["operating_hours"].iloc[0]
    filled = seg[SENSORS].ffill()
    for c in SENSORS:
        out[f"{c}_now"] = filled[c]
        out[f"{c}_mean8"] = seg[c].rolling(8, min_periods=1).mean()
    out["vibration_std24"] = seg["vibration"].rolling(24, min_periods=3).std()
    for c in ["temperature", "vibration"]:
        # expanding mean of the first rows after a reset: past values only
        base = seg[c].expanding().mean()
        if len(seg) > BASELINE_ROWS:
            base.iloc[BASELINE_ROWS:] = base.iloc[BASELINE_ROWS - 1]
        out[f"{c}_rise"] = out[f"{c}_mean8"] - base
    out["vibration_trend"] = out["vibration_mean8"] - seg["vibration"].rolling(24, min_periods=1).mean()
    out["missing_share8"] = seg[SENSORS].isna().mean(axis=1).rolling(8, min_periods=1).mean()
    return out


def build(df, horizon=config.HORIZON_HOURS):
    """Add segment ids, features, label (1 = fault within horizon) and usability flags."""
    df = validate(df)
    after_event = df.groupby("machine_id")["maintenance_event"].shift().fillna("none") != "none"
    df["segment"] = after_event.astype(int).groupby(df["machine_id"]).cumsum()
    feats, label, usable, to_fault = [], [], [], []
    for _, seg in df.groupby(["machine_id", "segment"], sort=False):
        feats.append(_segment_features(seg))
        last = seg.iloc[-1]
        hours = last["operating_hours"] - seg["operating_hours"]
        failed = last["maintenance_event"] == "corrective" or pd.notna(last["fault_date"])
        is_fault_row = pd.Series(False, index=seg.index)
        if failed:
            is_fault_row.iloc[-1] = True
            label.append(((hours <= horizon) & ~is_fault_row).astype(int))
            usable.append(~is_fault_row)          # the fault reading itself is excluded
            to_fault.append(hours.astype(float))
        else:
            label.append(pd.Series(0, index=seg.index))
            usable.append(hours >= horizon)       # censored: outcome not yet known
            to_fault.append(pd.Series(np.nan, index=seg.index))
    df = df.join(pd.concat(feats))
    df["label"] = pd.concat(label)
    df["usable"] = pd.concat(usable)
    df["hours_to_fault"] = pd.concat(to_fault)
    return df
