import io
import os
import re
import tempfile
import unittest

import numpy as np
import pandas as pd

work = tempfile.mkdtemp()
os.environ.update(ADMIN_PASSWORD="test-admin-123", DB_PATH=os.path.join(work, "t.db"),
                  MODEL_DIR=os.path.join(work, "models"), DATA_DIR=os.path.join(work, "data"))

from ml import evaluate, features, predict, train          # noqa: E402
from ml.simulate import simulate                          # noqa: E402
from webapp.app import create_app                         # noqa: E402

app = create_app()
bundle = predict.load()
raw = simulate()
built = features.build(raw)
built["score"] = bundle["model"].score(built)


def first_segmented_machine():
    for _, g in built.groupby("machine_id"):
        if g["segment"].max() >= 1:
            return g


class Acceptance(unittest.TestCase):
    def test_at01_maintenance_reset_boundary(self):
        g = first_segmented_machine()
        after = g[g["segment"] == 1]
        self.assertEqual(after["hours_since_maintenance"].iloc[0], 0)
        changed = raw.copy()
        before = g[g["segment"] == 0]["timestamp"]
        mask = (changed["machine_id"] == g["machine_id"].iloc[0]) & changed["timestamp"].isin(before)
        changed.loc[mask, "vibration"] += 50
        again = features.build(changed)
        same = again.loc[after.index, features.FEATURES]
        pd.testing.assert_frame_equal(same, after[features.FEATURES])
        print(f"\nAT-01 {g['machine_id'].iloc[0]}: pre-maintenance vibration +50 changed 0 of "
              f"{len(after)} post-reset feature rows")

    def test_at02_new_machine_states_limits(self):
        new = simulate(n_machines=1, n_days=20, seed=999, start="2027-01-01")
        new["machine_id"], new["maintenance_event"], new["fault_date"] = "NEW-01", "none", pd.NaT
        out = predict.assess(bundle, features.build(new))[0]
        self.assertEqual(out["confidence"], "Low")
        self.assertTrue(any("No failure history" in x for x in out["limits"]))
        print("\nAT-02", out["confidence"], "confidence;", out["limits"])

    def test_at03_reduced_capacity_recalculates(self):
        frame = built[built["timestamp"] >= bundle["meta"]["split"]["validation_before"]]
        use = frame[frame["usable"]]
        alerts = evaluate.alert_points(use, use["score"], bundle["threshold"])
        full = evaluate.schedule(frame, alerts, tech_hours=8)
        low = evaluate.schedule(frame, alerts, tech_hours=2)
        none = evaluate.schedule(frame, alerts, tech_hours=0)
        self.assertLess(low["capacity_per_day"], full["capacity_per_day"])
        self.assertEqual(none["inspections"], 0)
        self.assertEqual(none["missed"], none["events"])
        for name, r in (("8 h", full), ("2 h", low), ("0 h", none)):
            print(f"\nAT-03 {name}: inspections={r['inspections']} deferred={r['deferred']} "
                  f"caught={r['caught']} missed={r['missed']} cost={r['cost']:.0f}", end="")

    def test_serviced_machine_has_no_forecast(self):
        g = first_segmented_machine()
        upto = g[g["segment"] == 0]["timestamp"].max()      # ends on the maintenance row
        cut = raw[(raw["machine_id"] == g["machine_id"].iloc[0]) & (raw["timestamp"] <= upto)]
        out = predict.assess(bundle, features.build(cut))[0]
        self.assertEqual(out["level"], "Serviced")
        self.assertIsNone(out["risk"])

    def test_nfr01_no_future_readings_in_features(self):
        g = first_segmented_machine()
        cut = g["timestamp"].iloc[len(g) // 2]
        early = features.build(raw[raw["timestamp"] <= cut])
        early = early[early["machine_id"] == g["machine_id"].iloc[0]]
        later = g[g["timestamp"] <= cut]
        np.testing.assert_allclose(early[features.FEATURES].to_numpy(float),
                                   later[features.FEATURES].to_numpy(float), equal_nan=True)
        self.assertFalse(built.loc[built["hours_to_fault"] == 0, "usable"].any())

    def test_nfr03_override_audit_replay_and_access(self):
        c = app.test_client()
        token = lambda url: re.search(r'name="csrf" value="(\w+)"', c.get(url).text).group(1)
        self.assertEqual(c.get("/dashboard").status_code, 302)
        self.assertEqual(c.post("/login", data={}).status_code, 400)          # CSRF
        c.post("/login", data={"csrf": token("/login"), "username": "technician", "password": "demo1234"})
        self.assertEqual(c.get("/admin").status_code, 403)
        self.assertIn("REPLAY MODE", c.get("/replay").text)
        c.post("/override/M01", data={"csrf": token("/machines/M01"), "decision": "force", "note": "<b>noise</b>"})
        page = c.get("/machines/M01").text
        self.assertIn("Inspect (manual request)", page)
        self.assertNotIn("<b>noise</b>", page)                                # escaped
        sample = c.get("/sample-trace.csv").data
        r = c.post("/analyze", data={"csrf": token("/analyze"), "trace": (io.BytesIO(sample), "n.csv")})
        self.assertIn("NEW-01", r.text)
        r = c.post("/analyze", data={"csrf": token("/analyze"), "trace": (io.BytesIO(b"a,b\n1,2"), "n.csv")})
        self.assertIn("Missing columns", r.text)
        c.post("/logout", data={"csrf": token("/analyze")})
        c.post("/admin/login", data={"csrf": token("/admin/login"), "username": "admin", "password": "test-admin-123"})
        self.assertIn("override", c.get("/admin/audit").text)
        small = simulate(n_machines=8, n_days=300, seed=5).to_csv(index=False).encode()
        r = c.post("/admin/data", data={"csrf": token("/admin/data"), "horizon": "24",
                                        "data": (io.BytesIO(small), "mine.csv")}, follow_redirects=True)
        self.assertIn("Model retrained", r.text)
        self.assertEqual(c.get("/dashboard").status_code, 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
