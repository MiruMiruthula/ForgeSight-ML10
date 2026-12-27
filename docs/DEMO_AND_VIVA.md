# 3-5 minute demonstration script
1. Home page: the problem and the safety statement (30 s).
2. Sign in as technician: dashboard, open the riskiest machine, explain factors and limits (60 s).
3. Record an override and show it in the admin audit log (30 s).
4. Schedule: change 8 technician hours to 2 and read the missed-fault change (45 s).
5. Replay one machine (30 s).
6. Analyze: upload the sample new-machine trace and point to the applicability limits (45 s).
7. Accuracy page: baseline against models, and why the data being simulated matters (30 s).

# Questions to prepare
- Why not report accuracy? Faults are rare, so "never alert" would score high.
- How is leakage prevented? Past-only features, fault rows removed, horizon purge at the training split.
- Why choose the threshold on validation? So test results stay unseen.
- What is the model range? Spread of 12 models fitted on resampled maintenance periods. It is not a
  guaranteed confidence interval.
- What happens at CP-5? Change hours on the Schedule page; upload the new trace on Analyze.
