# QFL_IDS supervisor extended validation — final report

## Overall decision

**PARTIAL — COMPUTATIONAL OR SCIENTIFIC LIMITATIONS.** The central 20-seed × four-size Rare-Class matrix (80 cells) is complete and validated; the paired E2 aggregation comparison covers all 20 seeds and validates the 15 new runs. The large-sample model gate did not complete its initial 10k pilot, so 25k and 50k model evaluation is not run. No E4 or E7–E9 experiments were started.

## Completion ledger

- Data: 20 seeds × 600/1,200/2,400/4,800 nested artifacts; 80/80 validated, fixed validation/test identities per seed, source-trained-only preprocessing and zero split identity overlap.
- Central models: all 80 cells complete for fixed-config families; selected validation grids used by the existing protocol. Exact quantum SVC was restricted to 600 and 1,200.
- Federated: 20 paired seeds complete (five prior plus 15 new). Seed31 attempt01 failed and is preserved; attempt02 completed from scratch.
- 10k: seed42 attempt incomplete. Its manifest's `models_trained` field is initialized by the runner at execution start and does not establish completed fits; `completed_runs` is empty and no results.json exists.
- 25k/50k: no model runs.
- Natural Distribution: not run; not pooled with Rare-Class.
- Focused extension checkpoint tests: 4 passed. Full regression: 400 passed, 2 sklearn warnings.

## Rare-class and resource limits

| Train size | Mean class supports across 20 seeds, in fixed order Benign/DDoS/DoS/Mirai/Recon/Spoofing/Web/BruteForce/Malware |
|---:|---|
| 600 | 10.0 / 356.0 / 64.0 / 30.0 / 50.0 / 20.0 / 50.0 / 10.0 / 10.0 |
| 1200 | 18.0 / 821.0 / 184.0 / 37.0 / 50.0 / 20.0 / 50.0 / 10.0 / 10.0 |
| 2400 | 49.0 / 1696.0 / 400.0 / 115.0 / 50.0 / 20.0 / 50.0 / 10.0 / 10.0 |
| 4800 | 108.0 / 3458.0 / 818.0 / 256.0 / 50.0 / 40.0 / 50.0 / 10.0 / 10.0 |
| 10000 | 232.0 / 7255.0 / 1716.0 / 553.0 / 76.0 / 98.0 / 50.0 / 10.0 / 10.0 |
| 25000 | 588.0 / 18175.0 / 4317.0 / 1404.0 / 189.0 / 257.0 / 50.0 / 10.0 / 10.0 |
| 50000 | 1178.0 / 36385.0 / 8647.0 / 2817.0 / 380.0 / 521.0 / 50.0 / 12.0 / 10.0 |

At 50,000 rows the prepared class supports remain non-proportional and very low for some rare classes. A larger total n does not itself establish adequate class coverage. The three seed families and prepared larger samples derive from the same CICIoT2023 source pool.

## Federated budget

Three clients, five rounds, local epochs=3, 64 sampled gradient rows per client per round. The system has 600 training rows partitioned 204/200/196; each round samples 192 client rows total, and local epochs reuse them. Public logs do not retain the exact unique-row union across rounds; this is not fabricated.

## Scientific interpretation

The completed 20-seed small-size matrix enables descriptive stability estimates for the frozen Rare-Class protocol. E2 aggregation paired differences must be interpreted as sample/RNG variability over one source pool; no universal aggregation superiority is established. Classical and quantum-kernel results share PCA4 input but not a fully matched kernel procedure. The data do not isolate training size as the sole cause of performance changes because realized class supports and preprocessing fit also vary.

## Reproducibility and preservation

New results remain under `results/supervisor_extended_validation/`; reports and analysis files remain under this directory. Old E1–E6 clean results, supervisor revision archives, papers, source CSVs and manifests were left untouched. Added files are `run_e2_extended_federated.py` (attempt02-only checkpoint versioning hook), `run_e2_federated_recovery_batch.py`, `build_final_reports.py`, and focused coverage in `tests/test_supervisor_extended_validation.py`. Base federation/model algorithms and frozen scientific hyperparameters were not changed.

## Next step

Inspect the incomplete 10k attempt's execution log/process termination evidence without altering it, then decide whether a separately versioned retry is scientifically and computationally justified. Do not begin 25k/50k under the present memory envelope. Natural Distribution requires a separate frozen sampling protocol.
