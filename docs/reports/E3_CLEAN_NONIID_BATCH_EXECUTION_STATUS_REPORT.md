# E3 Clean Non-IID Batch Execution Status Report

**Status: PARTIAL — batch stopped at the first failed condition**  
**Date:** 2026-10-29

## 1. Executive summary

The pre-existing `seed=42, alpha=0.1` pilot was checked read-only. Of the 11 requested follow-up conditions, seven completed and passed the available artifact/provenance checks. The eighth attempt, `seed=2026, alpha=0.1`, failed while saving the selected checkpoint for `fed_class_noise`. In accordance with the execution protocol, no later condition was started. The complete 3-seed × 4-alpha matrix is therefore **not complete**, and no full-matrix means, standard deviations, or E2-versus-E3 comparison are reported.

| Outcome across the 12 planned seed-alpha conditions | Count |
|---|---:|
| Completed, including the pre-existing pilot | 8 |
| Failed condition | 1 |
| Not run after the failure | 3 |
| Execute attempts in this task | 8 (7 completed, 1 failed) |

The failed condition has one completed method artifact (`fed_sample`), but the paired condition is classified as **FAILED**, not completed. The incomplete `fed_class_noise` artifact is preserved as-is. No run was retried or resumed.

## 2. Pre-existing pilot: read-only verification and correction

The existing pilot at `results/clean_revalidation/e3_rare_seed42_alpha0.1/` was not rerun or modified. Its root manifest reports `COMPLETED`; the two methods share the recorded partition, synthetic landmark, Nyström transform, and initial-state provenance. The saved selected-checkpoint file hashes match the corresponding result records, the selected and test-used model-state hashes match, and each recorded round has effective Nyström rank 16.

The pilot report's prose says that 298 Mirai examples were predicted as Benign. This conflicts with its saved confusion matrix. Under the recorded class order (Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware), the Mirai row is `[0, 298, 0, 0, 0, 2, 0, 0, 0]`: **298 were predicted as DDoS and 2 as Spoofing; none were predicted as Benign.** The matrix, rather than the erroneous prose, is the basis for this correction. The pilot report itself remains unchanged.

## 3. Protocol and verification

All attempted follow-up conditions used the approved clean E3 runner and the stated protocol: rare-class clean artifacts (600/1,000/5,000 train/validation/test), three clients, class-wise Dirichlet partition, rank 16, kernel subsample 64, three local epochs, up to five rounds, learning rate and regularization 0.20, SGD, Crammer–Singer, synthetic landmarks, fixed four-qubit fidelity kernel, and `fed_sample` / `fed_class_noise` aggregation.

Before each attempted condition, the CLI dry-run checked its clean artifact and preprocessing identity, expected partition, fresh output path, and cache isolation. No legacy cache was used. The listed client sizes matched the deterministic readiness values for every attempted condition. Within each completed seed-alpha pair, the two aggregation arms share the recorded partition, landmark, Nyström transform, and initial state. Across alpha values within seed 42 and within seed 123, landmark, Nyström-transform, and initial-state fingerprints are also unchanged; partition fingerprints change with alpha as expected.

For the eight completed conditions, a read-only audit independently recomputed Macro-F1 and Balanced Accuracy from each saved confusion matrix and found agreement with `test_metrics.json` (absolute tolerance 1e-10). It also verified each selected-checkpoint file SHA-256 against `results.json`, selected-state equality with the final test-state hash, and rank 16 in all recorded rounds. These checks establish artifact consistency, not independent replication of the learning implementation.

## 4. Results from completed conditions

Values below are test metrics. `BA` means Balanced Accuracy. They are descriptive results for the completed clean rare-class runs only; rows from different partitions are not a controlled causal comparison of alpha alone. `selected` is the validation-selected round. Communication bytes are serialized accounting estimates, not measured network traffic. Runtime is the recorded local software-simulation runtime.

| Seed | Alpha | Client sizes | Weighted JSD (nats) | Aggregation | Accuracy | BA | Fixed-9 Macro-F1 | Selected round | Runtime (s) | Communication (bytes) |
|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | 0.1 | 318/169/113 | 0.142556 | fed_sample | 0.5876 | 0.198215 | 0.129630 | 5 | 40.00 | 101,396 |
| 42 | 0.1 | 318/169/113 | 0.142556 | fed_class_noise | 0.5880 | 0.199326 | 0.130083 | 5 | 46.02 | 101,396 |
| 42 | 0.5 | 284/228/88 | 0.078502 | fed_sample | 0.5756 | 0.224113 | 0.193571 | 1 | 46.00 | 101,436 |
| 42 | 0.5 | 284/228/88 | 0.078502 | fed_class_noise | 0.5102 | 0.227405 | 0.162235 | 2 | 45.63 | 101,436 |
| 42 | 1.0 | 103/215/282 | 0.035792 | fed_sample | 0.1566 | 0.228580 | 0.119891 | 4 | 43.73 | 101,621 |
| 42 | 1.0 | 103/215/282 | 0.035792 | fed_class_noise | 0.1574 | 0.229352 | 0.121848 | 5 | 43.49 | 101,621 |
| 42 | 10.0 | 226/181/193 | 0.003995 | fed_sample | 0.1776 | 0.214003 | 0.132954 | 5 | 44.13 | 101,581 |
| 42 | 10.0 | 226/181/193 | 0.003995 | fed_class_noise | 0.1766 | 0.212721 | 0.131996 | 5 | 35.31 | 101,581 |
| 123 | 0.1 | 121/31/448 | 0.149771 | fed_sample | 0.6088 | 0.210366 | 0.163915 | 5 | 48.44 | 101,311 |
| 123 | 0.1 | 121/31/448 | 0.149771 | fed_class_noise | 0.6114 | 0.217627 | 0.171002 | 5 | 41.45 | 101,311 |
| 123 | 0.5 | 236/73/291 | 0.025498 | fed_sample | 0.5860 | 0.292131 | 0.247195 | 5 | 45.36 | 101,801 |
| 123 | 0.5 | 236/73/291 | 0.025498 | fed_class_noise | 0.5824 | 0.263052 | 0.231968 | 5 | 41.69 | 101,801 |
| 123 | 1.0 | 162/359/79 | 0.039705 | fed_sample | 0.1628 | 0.215417 | 0.114242 | 4 | 40.52 | 101,626 |
| 123 | 1.0 | 162/359/79 | 0.039705 | fed_class_noise | 0.1512 | 0.216126 | 0.109977 | 4 | 40.50 | 101,626 |
| 123 | 10.0 | 163/190/247 | 0.008313 | fed_sample | 0.1898 | 0.258211 | 0.169340 | 5 | 40.76 | 101,646 |
| 123 | 10.0 | 163/190/247 | 0.008313 | fed_class_noise | 0.1898 | 0.260289 | 0.170776 | 5 | 41.17 | 101,646 |

### Paired aggregation differences for completed pairs

`fed_class_noise − fed_sample` fixed-9 Macro-F1 differences are:

| Seed | Alpha 0.1 | Alpha 0.5 | Alpha 1.0 | Alpha 10.0 |
|---:|---:|---:|---:|---:|
| 42 | +0.000453 | −0.031336 | +0.001957 | −0.000958 |
| 123 | +0.007087 | −0.015227 | −0.004265 | +0.001436 |

The direction varies by seed and alpha. The observed values do not establish a general performance advantage for either aggregation method. No three-seed summary is calculated because seed 2026 lacks the paired alpha-0.1 result and all three remaining seed-2026 alpha conditions were not run.

## 5. Small-client conditions

The seed-123, alpha-0.1 partition includes a 31-row client. Its per-round gradient sample size is 31, not 64; there is no evidence of duplication or partition alteration in the successful run records. The failed seed-2026, alpha-0.1 preflight/manifest reports clients of 104, 18, and 478 rows. Its `fed_sample` artifact records use of the actual 18 available rows for the small client's gradient sample; no oversampling is indicated. Because the paired aggregation failed, this is a partial condition and should not be used as a complete paired result.

## 6. Failure and unrun conditions

The `seed=2026, alpha=0.1` root manifest records `FAILED` with a Windows `PermissionError [WinError 5]` when atomically replacing `fed_class_noise/selected_validation_checkpoint.pkl.tmp` with `selected_validation_checkpoint.pkl`. The `fed_sample` arm has saved test metrics (Accuracy 0.1076, BA 0.249350, fixed-9 Macro-F1 0.095677, Weighted-F1 0.053692), but those are reported only as the completed arm of a failed paired condition. For `fed_class_noise`, round checkpoint files and both the destination and `.tmp` selected-checkpoint files remain, but no final `test_metrics.json`, `raw_results.csv`, `round_metrics.csv`, or method experiment manifest was found. Therefore there is no validated final metric for this arm. The artifacts were not modified.

Stopped and not run:

| Seed | Alpha | Expected client sizes | Status |
|---:|---:|---|---|
| 2026 | 0.5 | 58/119/423 | NOT RUN |
| 2026 | 1.0 | 292/162/146 | NOT RUN |
| 2026 | 10.0 | 311/154/135 | NOT RUN |

No automatic retry, resume, cleanup, or alternate parameter execution was performed. The failed directory is preserved. Of the 11 follow-up conditions, 7 completed and 4 remain unresolved: one failed plus three not run.

## 7. Interpretation and limitations

The completed runs show substantial seed- and alpha-associated variation, and the paired aggregation difference changes sign. The sampled Dirichlet alpha is not itself a complete measure of realized heterogeneity: observed weighted JSD and client-size imbalance should be considered alongside it. The descriptive data are insufficient for a reliable full alpha trend or robust aggregation conclusion.

This is a single-process software simulation over rare-class-quota samples drawn from the same CICIoT2023 source pool; the three seeds are not independent datasets. `fed_class_noise` is an aggregation rule, not a physical quantum-device noise measurement. The `locality` mode is neither formal Differential Privacy nor secure aggregation. Communication-byte values are payload accounting, not network measurements. Rare-class supports limit class-level generalization. The central Nyström SVC is not part of this E3 run.

## 8. Source artifacts

- Pilot: `results/clean_revalidation/e3_rare_seed42_alpha0.1/run_manifest.json`, `results.json`, and each aggregation's `experiment_manifest.json`, `test_metrics.json`, `round_metrics.csv`, and checkpoint files.
- Seven newly completed conditions: the corresponding `results/clean_revalidation/e3_rare_seed{42|123}_alpha{0.5|1|10}/` folders and `results/clean_revalidation/e3_rare_seed123_alpha0.1/`.
- Failed condition: `results/clean_revalidation/e3_rare_seed2026_alpha0.1/run_manifest.json` and the existing per-method artifact folders.
- E3 protocol and planned partition sizes: `E3_CLEAN_NONIID_READINESS_REPORT.md` and `configs/e3_clean_noniid_reference.yaml`.

## 9. Final status

The requested E3 matrix is **PARTIAL**: 8 of 12 seed-alpha conditions have validated paired results (including the pre-existing pilot), 1 condition failed during checkpoint persistence, and 3 conditions were not run because execution stopped at the first failure. The E3 full three-seed/four-alpha report must not be presented as complete. E4–E9 were not started.
