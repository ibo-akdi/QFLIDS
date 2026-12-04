# E2 Clean Rare-Class: Three-Seed Comparison

## 1. Executive summary

Seed 2026 E2 Clean Rare-Class execution completed successfully in **148.236 s**. The three evaluated arms were `fed_sample`, `fed_class_noise`, and centralized rank-16 Nyström SVC. Both federated arms selected round 5 by validation Macro-F1 and passed the new final-state provenance audit: the checkpoint state hash and final-test state hash were separately persisted and equal, with checkpoint, dataset, config, partition, landmark, and Nyström-transform provenance matching.

Across seeds 42, 123, and 2026, the descriptive mean Macro-F1 was 0.132639 for `fed_sample`, 0.132707 for `fed_class_noise`, and 0.180548 for the centralized SVC. The mean paired difference (`fed_class_noise − fed_sample`) was only +0.000067 Macro-F1 and +0.000257 Balanced Accuracy, with different signs/effect sizes across seeds. This is not evidence of a consistent aggregation advantage. The centralized SVC had higher Macro-F1 in all three seeds, but it uses a different optimization procedure from federated SGD. These are three samples from one CICIoT2023 source pool under the rare-class quota protocol, not three independent datasets; no statistical-significance claim is made.

**Seed 123 provenance wording is retained:** execution `COMPLETED`; independent checkpoint provenance verification `PARTIAL`, because the old run does not contain a separate literal final-test-state hash. Seed 42 has no selected-checkpoint artifact record in its parent manifest. These historical limitations do not apply to the newly verified Seed 2026 checkpoint records.

## 2. Protocol and data verification

All three runs use the Rare-Class Clean protocol with 600 training, 1,000 validation, and 5,000 test rows, nine fixed labels, three class-stratified IID clients, rank-16 Nyström features, kernel subsample 64, SGD, learning rate 0.20, three local epochs, at most five rounds, regularization 0.20, and Crammer–Singer multiclass optimization. The federated arms are `fed_sample` and `fed_class_noise`; the central control is rank-16 Nyström SVC. The central SVC and federated SGD do not optimize an identical training objective/solver.

Seed 2026 dry-run and execution used config `configs/e2_clean_rare_seed2026_reference.yaml` (SHA-256 `8b7a835b4404ff98026d9c7350d62287d3b63de8dc5033d931d2cb7512979756`). Its train, validation, and test NPZ SHA-256 values matched the E1 clean Seed 2026 artifacts; preprocessing SHA-256 was `db9ce7b6f2cb06526cd952855a75e8ef986788c800f5bdda4cab63d63bb7136d`, with train-only fit provenance and bitwise matching encoded splits. Train/validation, train/test, and validation/test overlap were all zero. Test supports were Benign 100, DDoS 2,825, DoS 501, Mirai 300, Recon 453, Spoofing 200, Web 433, BruteForce 100, and Malware 88.

The E2 protocol is quota-controlled rare-class sampling. It differs from the natural-prior E1 protocol and does not represent the naturally occurring class prevalence. The three seeds resample from the same source dataset; their test sets are not independent data collections.

## 3. Seed 2026 results

All test metrics below are from the completed Seed 2026 `results.json` and method `test_metrics.json` artifacts. Federated Macro-F1 is the fixed nine-class metric. Central weighted-F1 is **derived from the saved per-class F1 and support values**, because the central result object does not store a separate weighted-F1 field.

| Method | Accuracy | Balanced Accuracy | Fixed-9 Macro-F1 | Weighted-F1 | Validation Macro-F1 | Selected round | Method runtime (s) | Communication bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Federated Nyström — `fed_sample` | 0.143200 | 0.278583 | 0.151118 | 0.086438 | 0.131419 | 5 | 44.963 | 101,646 |
| Federated Nyström — `fed_class_noise` | 0.143200 | 0.278583 | 0.151145 | 0.086435 | 0.131351 | 5 | 49.717 | 101,646 |
| Central Nyström SVC | 0.618600 | 0.275707 | 0.228466 | 0.557209¹ | 0.197436 | N/A | Fit 0.014; kernels 46.195² | N/A |

¹ Computed using the standard support-weighted mean of the recorded class F1 scores; no predictions or model were recomputed. ² Train 2.769 s, validation 4.452 s, test 38.974 s. These are recorded kernel-computation durations; central SVC fit alone was 0.014 s. The runner wall-clock time was 148.236 s.

The federated arms have effectively identical scores in this seed: `fed_class_noise − fed_sample` was +0.000027 Macro-F1, 0.000000 Balanced Accuracy, and 0.000000 Accuracy. Validation Macro-F1 was slightly higher for `fed_sample`; both arms selected round 5 based only on validation. No test metric was used to choose the checkpoint.

### 3.1. Seed 2026 per-class test results

Each cell is Precision / Recall / F1. Supports are from the fixed 5,000-row test split.

| Class (support) | `fed_sample` P/R/F1 | `fed_class_noise` P/R/F1 | Central SVC P/R/F1 |
|---|---:|---:|---:|
| Benign (100) | 0.2875 / 0.2300 / 0.2556 | 0.2875 / 0.2300 / 0.2556 | 0.2178 / 0.4400 / 0.2914 |
| DDoS (2,825) | 0.6000 / 0.0011 / 0.0021 | 0.6000 / 0.0011 / 0.0021 | 0.7702 / 0.9596 / 0.8545 |
| DoS (501) | 0.2860 / 0.2774 / 0.2817 | 0.2860 / 0.2774 / 0.2817 | 0.4194 / 0.1297 / 0.1982 |
| Mirai (300) | 0.0913 / 0.9767 / 0.1670 | 0.0913 / 0.9767 / 0.1670 | 0 / 0 / 0 |
| Recon (453) | 0.3158 / 0.0265 / 0.0489 | 0.3077 / 0.0265 / 0.0488 | 0.2500 / 0.0287 / 0.0515 |
| Spoofing (200) | 0.2727 / 0.0150 / 0.0284 | 0.2727 / 0.0150 / 0.0284 | 0.2581 / 0.0400 / 0.0693 |
| Web (433) | 0.3270 / 0.4365 / 0.3739 | 0.3270 / 0.4365 / 0.3739 | 0.4026 / 0.4919 / 0.4428 |
| BruteForce (100) | 0.0931 / 0.5100 / 0.1574 | 0.0931 / 0.5100 / 0.1574 | 0.0797 / 0.3800 / 0.1317 |
| Malware (88) | 0.0667 / 0.0341 / 0.0451 | 0.0682 / 0.0341 / 0.0455 | 0.0323 / 0.0114 / 0.0168 |

The two federated arms predicted 340 of 2,825 DDoS examples as DoS and 2,474 as Mirai. DDoS Recall was 0.001062. The central SVC predicted 86 DDoS examples as DoS and two as Mirai; its DDoS Recall was 0.959646. The central model’s high accuracy and weighted-F1 are driven mainly by its DDoS performance; they coexist with zero Mirai Recall and low Recall for several other classes. Malware Recall was 0.0341 for both federated arms and 0.0114 for the central SVC. Web Recall was 0.4365 for both federated arms and 0.4919 for the central SVC.

## 4. Three-seed comparison

Means and sample standard deviations use the three seed-level scores (`ddof=1`). All values are descriptive only.

### 4.1. Fixed-9 Macro-F1

| Model | Seed 42 | Seed 123 | Seed 2026 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| `fed_sample` | 0.094912 | 0.151888 | 0.151118 | 0.132639 | 0.032675 |
| `fed_class_noise` | 0.094484 | 0.152491 | 0.151145 | 0.132707 | 0.033108 |
| Central Nyström SVC | 0.146199 | 0.166978 | 0.228466 | 0.180548 | 0.042779 |

### 4.2. Balanced Accuracy

| Model | Seed 42 | Seed 123 | Seed 2026 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| `fed_sample` | 0.230625 | 0.260930 | 0.278583 | 0.256713 | 0.024255 |
| `fed_class_noise` | 0.230368 | 0.261956 | 0.278583 | 0.256969 | 0.024491 |
| Central Nyström SVC | 0.267171 | 0.286628 | 0.275707 | 0.276502 | 0.009753 |

### 4.3. Accuracy (supplementary)

| Model | Seed 42 | Seed 123 | Seed 2026 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| `fed_sample` | 0.133400 | 0.157400 | 0.143200 | 0.144667 | 0.012067 |
| `fed_class_noise` | 0.133200 | 0.158200 | 0.143200 | 0.144867 | 0.012583 |
| Central Nyström SVC | 0.155200 | 0.172600 | 0.618600 | 0.315467 | 0.262665 |

The high central-SVC accuracy variation reflects the seed-2026 split/model outcome and should not be read as stable performance. Macro-F1 and Balanced Accuracy are more informative for this imbalanced nine-class task.

## 5. Paired aggregation differences

Differences are calculated within each seed as `fed_class_noise − fed_sample`; the mean and sample SD are over the three paired differences.

| Metric | Seed 42 | Seed 123 | Seed 2026 | Mean paired difference | Sample SD |
|---|---:|---:|---:|---:|---:|
| Fixed-9 Macro-F1 | -0.000427 | +0.000602 | +0.000027 | +0.000067 | 0.000516 |
| Balanced Accuracy | -0.000257 | +0.001026 | +0.000000 | +0.000257 | 0.000679 |
| Accuracy | -0.000200 | +0.000800 | +0.000000 | +0.000200 | 0.000529 |

The direction is not consistent in all seeds: `fed_class_noise` is lower than `fed_sample` in seed 42, slightly higher in seed 123, and nearly tied in seed 2026. The small average differences do not support a stable advantage claim.

## 6. Class-level variation across seeds

Selected test Recall values show the primary class-level instability. Test support was fixed by the rare-class protocol (DDoS 2,825; DoS 501; Web 433; BruteForce 100; Malware 88) across these artifacts.

| Model | Class | Seed 42 Recall | Seed 123 Recall | Seed 2026 Recall |
|---|---|---:|---:|---:|
| `fed_sample` | DDoS | 0.0053 | 0.0021 | 0.0011 |
| `fed_sample` | DoS | 0.9860 | 0.9920 | 0.2774 |
| `fed_sample` | Web | 0.0670 | 0.3926 | 0.4365 |
| `fed_sample` | BruteForce | 0.4800 | 0.4300 | 0.5100 |
| `fed_sample` | Malware | 0.0114 | 0.0795 | 0.0341 |
| `fed_class_noise` | DDoS | 0.0053 | 0.0021 | 0.0011 |
| `fed_class_noise` | DoS | 0.9860 | 0.9920 | 0.2774 |
| `fed_class_noise` | Web | 0.0647 | 0.4018 | 0.4365 |
| `fed_class_noise` | BruteForce | 0.4800 | 0.4300 | 0.5100 |
| `fed_class_noise` | Malware | 0.0114 | 0.0795 | 0.0341 |
| Central Nyström SVC | DDoS | 0.0046 | 0.0004 | 0.9596 |
| Central Nyström SVC | DoS | 0.9980 | 0.9940 | 0.1297 |
| Central Nyström SVC | Web | 0.2771 | 0.5774 | 0.4919 |
| Central Nyström SVC | BruteForce | 0.5400 | 0.3600 | 0.3800 |
| Central Nyström SVC | Malware | 0.0909 | 0.1591 | 0.0114 |

The two federated variants share almost identical predictions in all three seeds. In seeds 42 and 123, the dominant federated error was DDoS → DoS (2,753 and 2,776 examples for `fed_sample`). In seed 2026, the dominant error destination changed: 2,474 DDoS examples were assigned to Mirai, while 340 were assigned to DoS. Thus, poor federated DDoS recognition persisted, but the specific confusion pathway did not remain constant. The central SVC’s seed-2026 DDoS result also differs sharply from its first two seeds. These shifts show substantial sample/seed sensitivity; they do not identify a causal mechanism.

## 7. Validation selection and checkpoint provenance

| Seed | Run execution | `fed_sample` selected round | `fed_class_noise` selected round | Independent provenance note |
|---:|---|---:|---:|---|
| 42 | COMPLETED | 5 | 5 | Parent manifest has no selected-checkpoint artifact records; do not claim independent checkpoint-file verification. |
| 123 | COMPLETED | 5 | 5 | PARTIAL: checkpoint file/state and equality boolean were present, but a separate literal final-test-state hash was absent. Do not synthesize it. |
| 2026 | COMPLETED | 5 | 5 | PASS: checkpoint and final-test model-state hashes are separately persisted and equal for both federated arms. |

For Seed 2026, the federated model-state identifiers are `67f1de47c927` (`fed_sample`) and `95b1b11b5847` (`fed_class_noise`). They are 12-character SHA-256 prefixes returned by `GlobalState.to_hash()`, not full artifact SHA-256 values. The selected checkpoint files have full SHA-256 values `36b09c0269d78884ba5b13e58a0dd70f79d1ba218d1c3da2471551b9cf6c6348` and `0544a3ea5bffdee3515163d9864a83414f520ae0729e06af8ba2c6ba0c0915eb`, respectively. Each checkpoint's selected round and validation metrics match the round record; its embedded model-state hash, dataset fingerprint, seed/config/aggregation context, client partition fingerprints, landmark hash, and Nyström-transform hash match the run records. In both `results.json` and `run_manifest.json`, the `selected_model_state_hash` and `final_test_model_state_hash` fields are present separately and equal; the equality boolean also is true. A separate checkpoint-file SHA is stored and verified.

Only validation Macro-F1 (then validation Balanced Accuracy as tie-breaker) selected the federated checkpoints. Seed 2026 selected round 5 for both arms. The central SVC uses fixed C=5 and has validation metrics recorded; it has no federated round checkpoint.

## 8. Runtime and communication

| Seed | Whole-run runtime (s) | `fed_sample` method runtime (s) | `fed_class_noise` method runtime (s) | Communication per federated arm (bytes) |
|---:|---:|---:|---:|---:|
| 42 | 126.380 | 38.771 | 42.068 | 101,646 |
| 123 | 150.939 | 44.716 | 51.269 | 101,646 |
| 2026 | 148.236 | 44.963 | 49.717 | 101,646 |

These communication values are serialized payload accounting from a single-process software simulation, not measurements of a physical network, latency, secure aggregation, or edge-device communication. The central model has no federative communication cost; its kernel computation is reported separately in its run artifacts. Wall-clock runtimes depend on the execution environment and are not hardware-generalizable.

## 9. Interpretation and limitations

1. **Aggregation:** `fed_class_noise` has marginally higher three-seed mean Macro-F1 and Balanced Accuracy, but its paired differences vary by seed and are near zero. A consistent advantage is not demonstrated.
2. **Central versus federated:** Central Nyström SVC has higher Macro-F1 in each seed. It also has higher Balanced Accuracy in seeds 42 and 123, but slightly lower Balanced Accuracy than the federated arms in seed 2026. Its optimizer/objective differs from federated SGD, so this is not an isolated causal estimate of federation.
3. **Class failures:** Federated DDoS Recall is near zero in all seeds, while the main mistaken label changes in seed 2026. Web Recall improves from seed 42 to later seeds; Malware Recall remains low and varies with seed. Rare supports (especially Malware=88 and BruteForce=100) limit stable class-level conclusions.
4. **Provenance:** Seed 2026 is independently verified with distinct final-test state hashes. Seed 123 remains execution-completed but provenance-partial. Seed 42 metrics are usable as the recorded historical clean run, but its parent manifest does not contain selected-checkpoint artifacts for independent checkpoint verification.
5. **Scope:** These results use the rare-class quota protocol, not natural-prior CICIoT2023 sampling. The three seed splits are repeated samples from one source pool, not independent datasets. They do not justify significance testing or broad generalization.
6. **System claims:** The implementation is a single-process software federation simulation. `locality` is not formal end-to-end Differential Privacy and is not secure aggregation. This comparison provides no quantum-advantage evidence; the fixed four-qubit kernel is simulated.

## 10. Sources and artifact traceability

All reported values are drawn from the following existing run artifacts; Seed 42 and 123 files were read without modification.

| Seed | Primary result sources | Run/provenance sources |
|---:|---|---|
| 42 | `results/clean_revalidation/e2_rare_seed42_attempt02/results.json`; method `test_metrics.json`, `round_metrics.csv` | `run_manifest.json`; `E2_CLEAN_RARE_SEED42_ATTEMPT02_RESULTS_REPORT.md` |
| 123 | `results/clean_revalidation/e2_rare_seed123_attempt02/results.json`; method `test_metrics.json`, `round_metrics.csv` | `run_manifest.json`; method `experiment_manifest.json`; checkpoint files; `E2_CLEAN_SEED123_ATTEMPT02_RESULTS_REPORT.md` |
| 2026 | `results/clean_revalidation/e2_rare_seed2026/results.json`; method `test_metrics.json`, `round_metrics.csv` | `run_manifest.json`; method `experiment_manifest.json`; `selected_validation_checkpoint.pkl`; `config_snapshot.yaml`; Seed 2026 clean artifact manifest |

The central-method weighted-F1 entries, marked as derived above, were calculated directly from persisted per-class F1/support values. All other summary metrics and confusion counts are stored in the cited run outputs.

## 11. Conclusion and next step

The E2 clean rare-class comparison is complete descriptively across three seeds, with a stronger independent state-provenance record for the new Seed 2026 run. The central Nyström SVC has higher Macro-F1 in all three recorded seeds, while the federated aggregation variants remain practically tied and do not show a stable ordering. Class-level behavior—especially DDoS and Malware—varies substantially and remains weak for the federated model.

Before starting E3, the next controlled step should be a clean E3 preflight that checks its intended Non-IID partition protocol against these clean artifacts and confirms an isolated output location. E3–E9 were not started as part of this work.
