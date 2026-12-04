# 10k–50k Rare-Class scalability status

## Outcomes

The first 10,000-row pilot was attempted at seed42. Source NPZ and manifest checks passed; the preprocessing fit completed on 10,000×46 training data. No model result or completed cell artifact was produced. After prolonged lack of observable progress, the operator stopped the process. The cause is unconfirmed, so it is recorded as an interrupted failure, not proven OOM. No retry was made. The run directory is preserved.

25,000 and 50,000-row model runs: NOT RUN because the 10k feasibility gate did not pass. Dense 25k and 50k Gram storage estimates (5 GB and 20 GB respectively for one float64 matrix) exceed available RAM observed at preflight (~2.30 GB free of ~17.0 GB); 50k is particularly infeasible without changing implementation, which is outside the frozen scope.

No 10k/25k/50k model performance is reported. The five-seed data packages exist, but sample-artifact creation is not model execution. Exact quantum-kernel SVC was not run beyond n=1,200.

## Pilot provenance and resource gate

Large data manifest SHA-256: `f95579820d29086481b4ff5c6717ad25636db51c02a26a0eef7ece07aa75a927`. Seed42/n10000 run manifest status is FAILED with `incomplete_before_model_results`; no `results.json` or completed model metrics exist. The root cause, including any resource-pressure contribution, is unconfirmed. This cell is excluded from statistics; no retry was made. The data artifact and fitted preprocessor are preserved.

## Decision

PARTIAL. Do not proceed to 25k/50k or wider 10k model runs until the incomplete pilot is technically diagnosed and the memory/runtime envelope is established. Any scalable solver or approximation different from the frozen model is a separately named experiment.
