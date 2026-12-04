# E2 Clean Rare-Class Multi-Seed Execution Report

**Status: PARTIAL — Seed 123 execution failed during result/checkpoint orchestration. Seed 2026 was NOT RUN.**

This report records the authorized seed-123 attempt and its existing artifacts. It does not treat the partial run as a completed E2 result or as a completed three-seed comparison. No retry, code/configuration change, or subsequent experiment was performed.

## 1. Preflight and execution

The two seed-specific dry-runs passed before execution. They validated the clean artifact and E1 references, preprocessing identity, expected 600/1,000/5,000 split sizes, zero cross-split overlap, seed/config/output allowlists, and absence of legacy cache use. Both dry-runs reported `PREFLIGHT_VALIDATED_NOT_RUN`; neither performed training nor created its output directory.

The authorized seed-123 command was invoked once with the readiness-verified arguments. It began the `fed_sample` federated Nyström run, completed its five rounds and wrote its test metrics and round records. The runner then exited with code 1 while validating the selected checkpoint context:

```text
KeyError: 'dataset_fingerprint_sha256'
```

The failure occurred in `src/clean_e2_runner.py` at the call to `validate_selected_checkpoint`, which reads `result["dataset_fingerprint_sha256"]`. The returned per-method result object did not contain that key. The parent run manifest consequently records `status: FAILED`, `error_type: KeyError`, and the missing key. Because the orchestration stopped there, `fed_class_noise` and the centralized Nyström SVC were not run. No seed-2026 execute command was issued.

Parent-manifest elapsed runtime before failure: **61.730 seconds** (recorded start/end UTC: 2026-10-29 10:17:42–10:18:43).

## 2. Observed run configuration and data checks

The seed-123 run manifest records:

| Item | Recorded value |
|---|---|
| Seed / protocol | 123 / `rare_class_clean` |
| Split sizes | 600 train / 1,000 validation / 5,000 test |
| Features / classes | 46 / 9, fixed class order |
| Partition | 3-client class-stratified IID; 204, 200, 196 rows |
| Optimizer | SGD; learning rate 0.20; 3 local epochs; regularization 0.20 |
| Federated budget | Up to 5 rounds; all 3 clients each round |
| Nyström / landmarks | Rank 16; synthetic landmarks; seed 123 |
| Gradient kernel sample | 64 per client |
| Aggregation arms requested | `fed_sample`, `fed_class_noise` |
| Central control requested | Nyström rank-16 SVC |
| Preprocessing | Train-fitted RobustScaler → PCA(4) → MinMaxScaler; validation/test transform only |
| Split overlap | Train–validation 0; train–test 0; validation–test 0 |
| Legacy cache | Not used |

The manifest says E1 preprocessing SHA-256 was verified and the train, validation, and test transformed arrays were bitwise equal to the corresponding E1 encoded artifacts. These are the recorded run checks; the overall experiment still failed at a later orchestration check.

## 3. Artifacts and partial `fed_sample` metrics

The new output directory `results/clean_revalidation/e2_rare_seed123/` now exists and must be treated as a failed, non-resumable attempt unless a separately authorized recovery plan is provided. Its parent `run_manifest.json` is marked FAILED and its `selected_validation_checkpoints` map is empty. The `fed_sample` subdirectory contains round records, a test metrics JSON/CSV, an experiment manifest, round-2 and round-4 snapshots, and `selected_validation_checkpoint.pkl`. The existence of that file does not establish that the runner's required context/state/hash validation passed; that validation is the point at which execution stopped.

The method-level `test_metrics.json` reports `status: success`, while the enclosing experiment manifest reports FAILED. Accordingly, these numbers are preserved here only as **partial diagnostic output**, not as a completed, validated method result:

| Partial `fed_sample` output | Value |
|---|---:|
| Accuracy | 0.1574 |
| Balanced Accuracy | 0.260930 |
| Fixed 9-class Macro-F1 | 0.151888 |
| Weighted-F1 | 0.081443 |
| Validation Macro-F1 by round | 0.113987, 0.100444, 0.132518, 0.143506, 0.147885 |
| Best validation round indicated by round metrics | 5 |
| Test/runtime fields in method output | train 9.585 s; inference 0.006 s; kernel 34.272 s; method total 44.007 s |
| Recorded communication | 101,646 bytes total (simulated payload accounting) |

The reported DDoS recall is 0.002124 (6/2,825); 2,776 of 2,825 DDoS test rows were assigned to DoS. Other per-class recalls in the partial method output are Benign 0.3200, DoS 0.9920, Mirai 0, Recon 0.0221, Spoofing 0.1100, Web 0.3926, BruteForce 0.4300, and Malware 0.0795. These values must not be interpreted as a validated final comparison because the parent runner did not complete its post-method checks.

The selected checkpoint file exists; its observed SHA-256 is `acf00dc868fa07f957787995ef7a7632c9be60d5d2e7e6ada97ae21f330ef92d`. The complete expected validation of checkpoint round, checkpoint provenance, dataset/config/partition context, manifest-recorded checkpoint SHA, and equality between the checkpoint state and the final tested state did **not** complete. Therefore checkpoint verification status is **NOT VERIFIED**, not PASS.

## 4. Seed statuses

| Seed | Status | Reason |
|---|---|---|
| 42 | COMPLETED (pre-existing reference) | E2 Clean Rare-Class Attempt02; not modified or rerun |
| 123 | FAILED / partial artifacts | `KeyError` during selected-checkpoint validation after `fed_sample`; other required methods did not run |
| 2026 | NOT RUN | Seed 123 did not pass completion and validation gates |

No three-seed mean or sample standard deviation is calculated: only seed 42 is a completed prior reference, and seed 123 is not a completed run. The two successful preflight dry-runs are readiness checks, not experimental observations.

## 5. Scientific interpretation and limits

The partial `fed_sample` artifact shows a severe DDoS-to-DoS confusion on this seed's test split, but it cannot support a complete E2 seed comparison. There are no seed-123 results for `fed_class_noise` or centralized Nyström SVC, so relative aggregation and centralized-versus-federated performance are unavailable. The existing seed-42 results remain the only completed clean E2 reference.

The central Nyström SVC and federated SGD optimize different objectives/optimization procedures; even after a successful rerun, score differences should not be attributed solely to federation. The recorded locality mode is a single-process simulation, not secure aggregation, process isolation, or an end-to-end differential privacy guarantee. Communication figures are simulated payload accounting, not physical network measurements.

## 6. Required follow-up before any continuation

The failure is a runner result-schema mismatch: the checkpoint validator expects `dataset_fingerprint_sha256` on a method result, while that field is not present there. This report does not alter code, configuration, or the failed output directory. Before another execution attempt, the runner/result contract needs an explicitly authorized minimal fix and focused validation. The failed directory should remain intact; a future attempt should use a new isolated output path. Seed 2026 should remain unstarted until seed 123's entire run, method set, checkpoint provenance, and final-state checks pass.

## 7. Source artifacts

- `results/clean_revalidation/e2_rare_seed123/run_manifest.json`
- `results/clean_revalidation/e2_rare_seed123/config_snapshot.yaml`
- `results/clean_revalidation/e2_rare_seed123/fed_sample/test_metrics.json`
- `results/clean_revalidation/e2_rare_seed123/fed_sample/raw_results.csv`
- `results/clean_revalidation/e2_rare_seed123/fed_sample/round_metrics.csv`
- `results/clean_revalidation/e2_rare_seed123/fed_sample/experiment_manifest.json`
- `results/clean_revalidation/e2_rare_seed123/fed_sample/selected_validation_checkpoint.pkl`
- `results/clean_revalidation/e2_rare_seed42_attempt02/` (read-only reference)
- `E2_CLEAN_MULTISEED_READINESS_REPORT.md` (preflight/protocol reference)
