"""Train, compare and save models.  Usage: python -m ml.train [--csv your_file.csv]"""
import argparse
import hashlib
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config, evaluate, features
from .simulate import simulate

NAMES = {"age": "Usage-age baseline", "logistic": "Logistic regression",
         "forest": "Random forest", "anomaly": "Isolation forest (anomaly)"}


class AgeBaseline:
    """Risk rises with hours since maintenance. No sensors."""
    def fit(self, X, y):
        self.scale = float(np.percentile(X["hours_since_maintenance"], 99)) or 1.0
        return self

    def score(self, X):
        return np.clip(X["hours_since_maintenance"].to_numpy() / self.scale, 0, 1)


class Classifier:
    def __init__(self, pipe):
        self.pipe = pipe

    def fit(self, X, y):
        self.pipe.fit(X[features.FEATURES], y)
        return self

    def score(self, X):
        return self.pipe.predict_proba(X[features.FEATURES])[:, 1]


class Anomaly:
    """Learns what healthy running looks like; higher score = more unusual."""
    def fit(self, X, y):
        cols = [c for c in features.FEATURES if c != "hours_since_maintenance"]
        self.cols = cols
        self.pipe = make_pipeline(SimpleImputer(strategy="median"),
                                  IsolationForest(n_estimators=80, random_state=config.SEED))
        self.pipe.fit(X.loc[y == 0, cols])
        raw = -self.pipe.score_samples(X[cols])
        self.lo, self.hi = float(raw.min()), float(raw.max())
        return self

    def score(self, X):
        raw = -self.pipe.score_samples(X[self.cols])
        return np.clip((raw - self.lo) / (self.hi - self.lo + 1e-9), 0, 1)


def logistic():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=2000, C=0.5))


def forest():
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=80, max_depth=8, min_samples_leaf=20,
                                                random_state=config.SEED, n_jobs=1))


def choose_threshold(val_full, val_use, score, horizon):
    """Lowest validation cost at the default technician capacity."""
    best = None
    for q in np.linspace(0.80, 0.997, 40):
        thr = float(np.quantile(score, q))
        alerts = evaluate.alert_points(val_use, score, thr)
        cost = evaluate.schedule(val_full, alerts, horizon=horizon)["cost"]
        if best is None or cost < best[0]:
            best = (cost, thr)
    return best[1], best[0]


def split(df):
    machines = sorted(df["machine_id"].unique())
    held = machines[-config.HELD_OUT_MACHINES:] if len(machines) >= 5 else []
    rest = df[~df["machine_id"].isin(held)]
    days = np.sort(rest["timestamp"].dt.normalize().unique())
    t1, t2 = days[int(len(days) * 0.6)], days[int(len(days) * 0.8)]
    train = rest[rest["timestamp"] < t1]
    val = rest[(rest["timestamp"] >= t1) & (rest["timestamp"] < t2)]
    test = rest[rest["timestamp"] >= t2]
    return train, val, test, df[df["machine_id"].isin(held)], held, (t1, t2)


def train(raw=None, horizon=config.HORIZON_HOURS, source="built-in synthetic simulator"):
    raw = simulate() if raw is None else raw
    df = features.build(raw, horizon)
    train_df, val, test, held_df, held, (t1, t2) = split(df)
    # training rows whose horizon crosses the split date are purged (no look-ahead)
    last_train_oh = train_df.groupby("machine_id")["operating_hours"].transform("max")
    train_use = train_df[train_df["usable"] & (train_df["operating_hours"] <= last_train_oh - horizon)]
    val_use, test_use = val[val["usable"]], test[test["usable"]]
    for name, part in (("training", train_use), ("validation", val_use)):
        if part["label"].nunique() < 2:
            raise ValueError(f"The {name} period has no recorded faults. Provide a longer history "
                             "with corrective maintenance events.")

    models = {"age": AgeBaseline(), "logistic": Classifier(logistic()),
              "forest": Classifier(forest()), "anomaly": Anomaly()}
    results, val_cost = {}, {}
    for key, model in models.items():
        model.fit(train_use, train_use["label"])
        score_val = model.score(val_use)
        thr, cost = choose_threshold(val, val_use, score_val, horizon)
        val_cost[key] = cost
        entry = {"name": NAMES[key], "threshold": thr, "validation_cost": cost}
        for part_name, full in (("test", test), ("held_out", held_df)):
            use = full[full["usable"]]
            if use.empty:
                continue
            s = model.score(use)
            alerts = evaluate.alert_points(use, s, thr)
            m = evaluate.event_metrics(full, alerts, horizon)
            m["average_precision"] = (round(float(average_precision_score(use["label"], s)), 3)
                                      if use["label"].nunique() == 2 else None)
            sched = evaluate.schedule(full, alerts, horizon=horizon)
            m["policy_cost"], m["caught_by_inspection"] = sched["cost"], sched["caught"]
            entry[part_name] = m
        results[key] = entry

    # chosen on validation only; test and held-out figures play no part
    chosen = min(("logistic", "forest"), key=val_cost.get)
    make = logistic if chosen == "logistic" else forest

    # Platt calibration on validation, so scores read as probabilities
    raw_val = np.clip(models[chosen].score(val_use), 1e-6, 1 - 1e-6)
    cal = LogisticRegression(C=1e6).fit(np.log(raw_val / (1 - raw_val)).reshape(-1, 1), val_use["label"])

    # uncertainty: refit on resampled maintenance segments and look at the spread
    rng = np.random.default_rng(config.SEED)
    groups = {k: g for k, g in train_use.groupby(["machine_id", "segment"])}
    keys = list(groups)
    ensemble = []
    while len(ensemble) < 12:
        pick = rng.integers(0, len(keys), len(keys))
        boot = pd.concat([groups[keys[i]] for i in pick])
        if boot["label"].nunique() == 2:
            ensemble.append(Classifier(logistic()).fit(boot, boot["label"]))

    chosen_thr = results[chosen]["threshold"]
    eval_full = pd.concat([test, held_df])
    eval_use = eval_full[eval_full["usable"]]
    eval_alerts = evaluate.alert_points(eval_use, models[chosen].score(eval_use), chosen_thr)
    lead = evaluate.event_metrics(eval_full, eval_alerts, horizon)["median_lead_hours"]

    healthy = train_use[train_use["label"] == 0][features.FEATURES].median().to_dict()
    ranges = train_use[features.FEATURES].quantile([0.005, 0.995])
    calibrated_val = cal.predict_proba(np.log(raw_val / (1 - raw_val)).reshape(-1, 1))[:, 1]
    version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    meta = {
        "version": version, "horizon_hours": horizon, "source": source,
        "data_sha256": hashlib.sha256(pd.util.hash_pandas_object(raw, index=False).values.tobytes()).hexdigest(),
        "rows": int(len(df)), "machines": sorted(df["machine_id"].unique().tolist()),
        "held_out": held, "train_machines": sorted(train_use["machine_id"].unique().tolist()),
        "split": {"train_before": str(pd.Timestamp(t1).date()), "validation_before": str(pd.Timestamp(t2).date())},
        "positive_share": round(float(train_use["label"].mean()), 4),
        "chosen": chosen, "results": results, "median_lead_hours": lead,
        "brier_validation": round(float(brier_score_loss(val_use["label"], calibrated_val)), 4),
        "settings": {"seed": config.SEED, "cooldown_hours": config.COOLDOWN_HOURS,
                     "forest": "80 trees, depth 8, leaf 20", "logistic": "C=0.5",
                     "ensemble_members": len(ensemble)},
    }
    bundle = {"model": models[chosen], "make": make.__name__, "calibrator": cal, "ensemble": ensemble,
              "threshold": chosen_thr, "healthy": healthy, "low": ranges.iloc[0].to_dict(),
              "high": ranges.iloc[1].to_dict(), "meta": meta}
    return bundle, df


def save(bundle, raw):
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw.to_csv(config.DATA_DIR / "active_data.csv", index=False)
    joblib.dump(bundle, config.MODEL_DIR / "model.joblib", compress=3)
    (config.MODEL_DIR / "metrics.json").write_text(json.dumps(bundle["meta"], indent=2))
    with open(config.MODEL_DIR / "experiment_log.jsonl", "a") as log:
        m = bundle["meta"]
        log.write(json.dumps({k: m[k] for k in ("version", "source", "horizon_hours", "chosen",
                                                "data_sha256", "settings")}) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", help="your own data file with the SRS columns")
    a = p.parse_args()
    raw = pd.read_csv(a.csv) if a.csv else simulate()
    bundle, _ = train(raw, source=a.csv or "built-in synthetic simulator")
    save(bundle, raw)
    print("Saved model", bundle["meta"]["version"], "chosen:", bundle["meta"]["chosen"])
    for r in bundle["meta"]["results"].values():
        for part in ("test", "held_out"):
            m = r.get(part)
            if m:
                print(f"{r['name']:28s}{part:9s} recall={m['event_recall']:.2f} ({m['events_caught']}/{m['events']}) "
                      f"FA/day={m['false_alarms_per_day']:.2f} lead={m['median_lead_hours']:.0f}h AP={m['average_precision']} cost={m['policy_cost']}")


if __name__ == "__main__":
    # import through the package so pickled classes are not tied to __main__
    from ml.train import main as run
    run()
