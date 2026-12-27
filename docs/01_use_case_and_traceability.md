# Use case (T1)
**User:** maintenance technician and workshop supervisor.
**Decision:** which machines to inspect today, within available technician hours.
**Target:** 1 if the machine has a fault within the next H operating hours (H = 24 by default).
**Output:** risk estimate, model range, confidence, lead time, key factors, limits, inspection queue.
**Exclusions:** automatic shutdown, machinery control, guaranteed failure prevention, live sensor feed.

# Event timeline and censoring (CP-1)
```
maintenance ──── healthy (label 0) ──── | last H hours (label 1) | FAULT ── reset
                                                                  ^ fault row never scored
maintenance ──── label 0 ──── | last H hours: unknown, excluded | preventive / end of data
```
At-risk examples are rows with a known outcome. Rows whose next H hours are cut off are censored.

# Feature availability ledger (NFR-01)
| Feature | Built from | Available at prediction time |
|---|---|---|
| hours since maintenance | running-hour counter, last reset | yes |
| current temperature, vibration, load | this row, or last reading in segment | yes |
| 8-row means, 24-row vibration spread | this and earlier rows since reset | yes |
| rise above post-maintenance level | first 12 rows after reset, past only | yes |
| vibration trend, missing share | this and earlier rows since reset | yes |
| fault_date, maintenance_event of later rows | used for labels only | **never a feature** |

# Requirement-to-test mapping
| ID | Where | Evidence |
|---|---|---|
| FR-01 | ml/features.py | AT-01, timeline above |
| FR-02 | ml/train.py | Accuracy page, docs/results_table.csv |
| FR-03 | split() and event_metrics() | time-ordered and held-out tables |
| FR-04 | evaluate.schedule(), Schedule page | AT-03 |
| FR-05 | Alerts and machine pages | screenshots 06, 07 |
| NFR-01 | features.py, fault rows excluded | test_nfr01 |
| NFR-02 | banner, footer, probability capped at 97% | screenshots |
| NFR-03 | override form, audit log, Replay page | test_nfr03 |
| AT-02 | predict.assess() limits | test_at02, screenshot 12 |
