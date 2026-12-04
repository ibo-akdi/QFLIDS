# E1 Clean Rare-Class: Three-Seed Comparison

## 1. Run status and scope

The requested E1 rare-class clean runs for seeds 42, 123, and 2026 are all recorded as `COMPLETED`; each produced results for the same 11-model set. This report compares only these three rare-class clean samples. Natural-prior E1, E2–E9, and any other experiment were not run in this step.

| Seed | Status | Train / validation / test | Runtime (s) | Config SHA-256 |
|---:|---|---:|---:|---|
| 42 | COMPLETED | 600 / 1,000 / 5,000 | 99.50 | `af34dbcd9dccb96478b71326e4ca469f08882d7ff999eadd0ae6175f5a710cb1` |
| 123 | COMPLETED | 600 / 1,000 / 5,000 | 178.15 | `af34dbcd9dccb96478b71326e4ca469f08882d7ff999eadd0ae6175f5a710cb1` |
| 2026 | COMPLETED | 600 / 1,000 / 5,000 | 346.90 | `af34dbcd9dccb96478b71326e4ca469f08882d7ff999eadd0ae6175f5a710cb1` |

## 2. Data integrity and protocol equivalence

All three runs reference the same clean rare-class YAML hash and the same source CSV fingerprints, while their sampled train/validation/test artifact hashes differ by seed. Each manifest records zero train–validation, train–test, and validation–test overlap; legacy cache use is `false`; each test split has 88 Malware examples. Scaler/PCA fit is recorded as train-only, with held-out splits transformed only. The per-split class supports are the same across these seeds, although sampled row identities differ; they are therefore distinct samples from a shared source pool, not independent datasets or event-level independent replications.

Artifact hash verification after seed 2026 execution:

| Prior seed | Manifest | Raw results | Per-class metrics | Validation-selected JSON |
|---:|---|---|---|---|
| 42 | unchanged | unchanged | unchanged | unchanged |
| 123 | unchanged | unchanged | unchanged | unchanged |

The comparisons use identical nominal model settings and 11 model names. In each seed, preprocessing and clean split fingerprints are recorded in that seed’s manifest. No inference is made that repeated source rows correspond to distinct physical network events; persistent event identifiers are unavailable.

## 3. All 11 models across seeds

Values are final test metrics from each run’s `E1/e1_raw_results.csv`; macro-F1 mean and sample standard deviation (`n−1`, three seeds) are descriptive only. The “best classical model” below means the highest Macro-F1 among fixed-configuration primary results, not a test-selected model.

| Model | S42 Macro / BA / Acc / W-F1 | S123 Macro / BA / Acc / W-F1 | S2026 Macro / BA / Acc / W-F1 | Macro-F1 mean ± sample SD | Min–max Macro-F1 |
|---|---|---|---|---:|---:|
| LogisticRegression | 0.3648 / 0.3988 / 0.6450 / 0.6253 | 0.3683 / 0.4081 / 0.6504 / 0.6287 | 0.3614 / 0.3697 / 0.6054 / 0.6089 | 0.3648 ± 0.0034 | 0.3614–0.3683 |
| ClassicalRBF_SVM | 0.0606 / 0.2327 / 0.1222 / 0.0304 | 0.0559 / 0.2200 / 0.1198 / 0.0291 | 0.0645 / 0.2197 / 0.1276 / 0.0347 | 0.0603 ± 0.0043 | 0.0559–0.0645 |
| RandomForest | 0.5290 / 0.5292 / 0.8488 / 0.8351 | 0.5463 / 0.5434 / 0.8436 / 0.8334 | 0.5649 / 0.5545 / 0.8444 / 0.8344 | 0.5467 ± 0.0180 | 0.5290–0.5649 |
| LightGBM | 0.5968 / 0.5893 / 0.8778 / 0.8731 | 0.6753 / 0.6662 / 0.8802 / 0.8789 | 0.6858 / 0.6691 / 0.8856 / 0.8832 | 0.6526 ± 0.0486 | 0.5968–0.6858 |
| XGBoost | 0.5968 / 0.5889 / 0.8800 / 0.8723 | 0.6455 / 0.6332 / 0.8708 / 0.8684 | 0.6759 / 0.6605 / 0.8854 / 0.8825 | 0.6394 ± 0.0399 | 0.5968–0.6759 |
| PCA4_LogisticRegression | 0.1818 / 0.2463 / 0.5882 / 0.5051 | 0.1900 / 0.2325 / 0.5924 / 0.5024 | 0.2000 / 0.2556 / 0.5906 / 0.5342 | 0.1906 ± 0.0091 | 0.1818–0.2000 |
| PCA4_ClassicalRBF_SVM | 0.1404 / 0.2877 / 0.1402 / 0.0602 | 0.1869 / 0.3014 / 0.1738 / 0.0946 | 0.1331 / 0.2464 / 0.1166 / 0.0693 | 0.1535 ± 0.0292 | 0.1331–0.1869 |
| PCA4_RandomForest | 0.5380 / 0.5319 / 0.8214 / 0.8178 | 0.5211 / 0.5163 / 0.8072 / 0.8049 | 0.5093 / 0.5016 / 0.8082 / 0.8018 | 0.5228 ± 0.0144 | 0.5093–0.5380 |
| PCA4_LightGBM | 0.5297 / 0.5262 / 0.8156 / 0.8120 | 0.4845 / 0.4870 / 0.7928 / 0.7909 | 0.5048 / 0.5066 / 0.7968 / 0.7947 | 0.5063 ± 0.0226 | 0.4845–0.5297 |
| PCA4_XGBoost | 0.5287 / 0.5184 / 0.8198 / 0.8145 | 0.5010 / 0.4966 / 0.8066 / 0.8012 | 0.5148 / 0.5106 / 0.7924 / 0.7902 | 0.5148 ± 0.0138 | 0.5010–0.5287 |
| QKSVM_Centralized_Clean | 0.1255 / 0.2763 / 0.1372 / 0.0556 | 0.2404 / 0.2823 / 0.6380 / 0.5529 | 0.2312 / 0.2697 / 0.5438 / 0.5290 | 0.1990 ± 0.0639 | 0.1255–0.2404 |

Seed 2026’s fixed-model best Macro-F1 was LightGBM (0.6858); seeds 42 and 123 also had LightGBM as the strongest fixed classical model (0.5968 and 0.6753). This descriptive ranking is specific to the rare-class clean protocol and three sampled seeds.

## 4. Fixed-parameter versus validation-selected SVM comparisons

These are deliberately separate comparisons. “Fixed” is the recorded E1 setting C=5 with balanced class weights. “Validation-selected” is the limited grid selected by validation Macro-F1 (tie-breaking as in the run manifest); the final test results below are reported only after selection. Do not compare a selected row as though it were the fixed row.

### 4.1 Fixed E1 setting (C=5, class_weight=balanced)

| Seed | Model | Test Macro-F1 | Test BA | Accuracy | Weighted-F1 |
|---:|---|---:|---:|---:|---:|
| 42 | QKSVM_Centralized_Clean | 0.1255 | 0.2763 | 0.1372 | 0.0556 |
| 42 | PCA4_ClassicalRBF_SVM | 0.1404 | 0.2877 | 0.1402 | 0.0602 |
| 123 | QKSVM_Centralized_Clean | 0.2404 | 0.2823 | 0.6380 | 0.5529 |
| 123 | PCA4_ClassicalRBF_SVM | 0.1869 | 0.3014 | 0.1738 | 0.0946 |
| 2026 | QKSVM_Centralized_Clean | 0.2312 | 0.2697 | 0.5438 | 0.5290 |
| 2026 | PCA4_ClassicalRBF_SVM | 0.1331 | 0.2464 | 0.1166 | 0.0693 |

### 4.2 Validation-selected settings and final test metrics

| Seed | Model | Selected C | Class weight | Validation Macro-F1 | Validation BA | Test Macro-F1 | Test BA | Test Accuracy |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 42 | QKSVM_IQP | 50 | none | 0.2243 | 0.2500 | 0.2095 | 0.2388 | 0.6518 |
| 42 | PCA4_RBF_SVM | 50 | none | 0.2321 | 0.2544 | 0.2239 | 0.2529 | 0.6602 |
| 123 | QKSVM_IQP | 50 | balanced | 0.3176 | 0.3361 | 0.2845 | 0.3037 | 0.6474 |
| 123 | PCA4_RBF_SVM | 50 | balanced | 0.2980 | 0.3329 | 0.2756 | 0.2998 | 0.6496 |
| 2026 | QKSVM_IQP | 50 | balanced | 0.2314 | 0.2573 | 0.2679 | 0.2960 | 0.5542 |
| 2026 | PCA4_RBF_SVM | 10 | none | 0.2235 | 0.2450 | 0.1984 | 0.2177 | 0.6412 |

Validation-selected QKSVM exceeded selected PCA4 RBF-SVM on test Macro-F1 in seeds 123 and 2026 but not seed 42. The observed paired differences (QKSVM minus PCA4 RBF-SVM) were:

- Seed 42: -0.0144.
- Seed 123: +0.0089.
- Seed 2026: +0.0695.

These three outcomes do not establish a consistent quantum-kernel advantage. Under the fixed C=5 balanced setting, PCA4 RBF-SVM Macro-F1 was slightly higher in seed 42, while QKSVM was higher in seeds 123 and 2026; the ranking remains seed-dependent.

## 5. Rare-class performance

Fixed-setting QKSVM test Recall / F1, with support shown as train/test:

| Class | Train / test support | Seed 42 Recall / F1 | Seed 123 Recall / F1 | Seed 2026 Recall / F1 |
|---|---:|---:|---:|---:|
| Benign | 10 / 100 | 0.340 / 0.332 | 0.400 / 0.308 | 0.440 / 0.270 |
| Web | 50 / 433 | 0.000 / 0.000 | 0.714 / 0.510 | 0.030 / 0.052 |
| BruteForce | 10 / 100 | 0.560 / 0.156 | 0.140 / 0.106 | 0.270 / 0.114 |
| Malware | 10 / 88 | 0.432 / 0.148 | 0.136 / 0.114 | 0.057 / 0.051 |
| DoS | 64 / 501 | 0.998 / 0.243 | 0.012 / 0.023 | 0.080 / 0.128 |
| Mirai | 30 / 300 | 0.003 / 0.006 | 0.010 / 0.019 | 0.307 / 0.207 |

Fixed-setting PCA4 RBF-SVM and validation-selected rare-class Recall/F1 are available in source per-class CSV/JSON files; the selected rows are summarized below for the same six classes:

| Seed | Selected model | Class | Test Recall | Test F1 | Support |
|---:|---|---|---:|---:|---:|
| 42 | QKSVM_IQP | Benign | 0.120 | 0.185 | 100 |
| 42 | QKSVM_IQP | Web | 0.801 | 0.507 | 433 |
| 42 | QKSVM_IQP | BruteForce | 0.020 | 0.033 | 100 |
| 42 | QKSVM_IQP | Malware | 0.000 | 0.000 | 88 |
| 42 | QKSVM_IQP | DoS | 0.000 | 0.000 | 501 |
| 42 | QKSVM_IQP | Mirai | 0.000 | 0.000 | 300 |
| 42 | PCA4_RBF_SVM | Benign | 0.140 | 0.190 | 100 |
| 42 | PCA4_RBF_SVM | Web | 0.813 | 0.515 | 433 |
| 42 | PCA4_RBF_SVM | BruteForce | 0.030 | 0.051 | 100 |
| 42 | PCA4_RBF_SVM | Malware | 0.000 | 0.000 | 88 |
| 42 | PCA4_RBF_SVM | DoS | 0.000 | 0.000 | 501 |
| 42 | PCA4_RBF_SVM | Mirai | 0.000 | 0.000 | 300 |
| 123 | QKSVM_IQP | Benign | 0.400 | 0.312 | 100 |
| 123 | QKSVM_IQP | Web | 0.746 | 0.528 | 433 |
| 123 | QKSVM_IQP | BruteForce | 0.070 | 0.073 | 100 |
| 123 | QKSVM_IQP | Malware | 0.125 | 0.115 | 88 |
| 123 | QKSVM_IQP | DoS | 0.084 | 0.140 | 501 |
| 123 | QKSVM_IQP | Mirai | 0.070 | 0.114 | 300 |
| 123 | PCA4_RBF_SVM | Benign | 0.390 | 0.312 | 100 |
| 123 | PCA4_RBF_SVM | Web | 0.739 | 0.529 | 433 |
| 123 | PCA4_RBF_SVM | BruteForce | 0.090 | 0.088 | 100 |
| 123 | PCA4_RBF_SVM | Malware | 0.159 | 0.133 | 88 |
| 123 | PCA4_RBF_SVM | DoS | 0.082 | 0.141 | 501 |
| 123 | PCA4_RBF_SVM | Mirai | 0.010 | 0.018 | 300 |
| 2026 | QKSVM_IQP | Benign | 0.390 | 0.264 | 100 |
| 2026 | QKSVM_IQP | Web | 0.090 | 0.149 | 433 |
| 2026 | QKSVM_IQP | BruteForce | 0.320 | 0.127 | 100 |
| 2026 | QKSVM_IQP | Malware | 0.091 | 0.067 | 88 |
| 2026 | QKSVM_IQP | DoS | 0.251 | 0.312 | 501 |
| 2026 | QKSVM_IQP | Mirai | 0.270 | 0.197 | 300 |
| 2026 | PCA4_RBF_SVM | Benign | 0.030 | 0.052 | 100 |
| 2026 | PCA4_RBF_SVM | Web | 0.464 | 0.366 | 433 |
| 2026 | PCA4_RBF_SVM | BruteForce | 0.000 | 0.000 | 100 |
| 2026 | PCA4_RBF_SVM | Malware | 0.000 | 0.000 | 88 |
| 2026 | PCA4_RBF_SVM | DoS | 0.000 | 0.000 | 501 |
| 2026 | PCA4_RBF_SVM | Mirai | 0.000 | 0.000 | 300 |

Recall for low-support classes varies substantially across sampled seeds and models. For fixed QKSVM, e.g., Web recall spans 0.000–0.714 and Malware recall 0.057–0.432; their test supports are 433 and 88. These results indicate instability and limited rare-class evidence, not a stable class-level capability.

## 6. Kernel diagnostics

| Seed | Entropy effective rank | Participation-ratio rank | Top-10 eigenvalue share | Centered one-hot KTA | Minimum eigenvalue | Train kernel time (s) | Validation kernel time (s) | Test kernel time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 2.2144 | 1.5970 | 0.994579 | 0.4388 | -2.54e-14 | 3.81 | 9.55 | 31.95 |
| 123 | 2.2376 | 1.5530 | 0.994381 | 0.3795 | -6.19e-14 | 3.04 | 8.02 | 35.94 |
| 2026 | 2.1860 | 1.5848 | 0.994451 | 0.4702 | -6.20e-14 | 4.46 | 12.03 | 41.92 |

All three recorded train Gram matrices are symmetric with unit diagonal and PSD within floating-point tolerance (minimum eigenvalues approximately −10⁻¹⁴). Effective-rank summaries remain low and similar; KTA varies across seed. These are diagnostics, not causal explanations for predictive performance.

## 7. Interpretation and limitations

- The fixed-setting classical results are led by tree ensembles, particularly LightGBM, while the fixed QKSVM and PCA4 RBF-SVM show markedly lower and variable multiclass Macro-F1. QKSVM does not show a consistent lead over the matched PCA4 RBF-SVM across seeds.
- Validation selection changes the comparison: the QKSVM grid chose C=50 for all seeds, with class weight varying by seed; PCA4 RBF-SVM chose C=50/no weighting for seed 42, C=50/balanced for seed 123, and C=10/no weighting for seed 2026. The selected QKSVM test Macro-F1 is 0.2095, 0.2845, and 0.2679; selected PCA4 RBF-SVM is 0.2239, 0.2756, and 0.1984. This is mixed evidence, not superiority.
- Test class supports include 100 Benign, 100 BruteForce, and 88 Malware examples in each sample; class support stability does not remove uncertainty from small minority supports. The seed samples come from one CICIoT2023 source pool and lack persistent event IDs, so row-level clean split hashes do not certify event-level independence.
- Three seeds support descriptive variability only. They are not independent dataset replications, and no significance or population-level superiority claim is warranted. Fixed and validation-selected comparisons are also different estimands and must remain separate.
- The model outputs and kernel diagnostics use the same rare-class clean protocol, but seeds have different sampled row identities and artifact fingerprints. E1 natural-prior, E2–E9, and historical runs remain outside this report.

## 8. Recommendation for next stage

This three-seed rare-class clean E1 is complete as a controlled, descriptive revalidation. Before launching any further protocol, review the recorded per-class failures and decide whether the next scientifically necessary question is the natural-prior clean E1 baseline or a separately approved federated E2 clean validation. Do not treat this report as validation of E2–E9 or as evidence that one model is generally superior.

## 9. Source files

- Seed 42: `results/clean_revalidation/e1_rare_seed42/run_manifest.json`, `results/clean_revalidation/e1_rare_seed42/E1/e1_raw_results.csv`, `results/clean_revalidation/e1_rare_seed42/E1/e1_per_class_metrics.csv`, `results/clean_revalidation/e1_rare_seed42/E1/validation_selected_results.json`, `results/clean_revalidation/e1_rare_seed42/kernels/kernel_diagnostics.json`, and `results/clean_revalidation/e1_rare_seed42/E1/validation_sweep.csv`.
- Seed 123: `results/clean_revalidation/e1_rare_seed123/run_manifest.json`, `results/clean_revalidation/e1_rare_seed123/E1/e1_raw_results.csv`, `results/clean_revalidation/e1_rare_seed123/E1/e1_per_class_metrics.csv`, `results/clean_revalidation/e1_rare_seed123/E1/validation_selected_results.json`, `results/clean_revalidation/e1_rare_seed123/kernels/kernel_diagnostics.json`, and `results/clean_revalidation/e1_rare_seed123/E1/validation_sweep.csv`.
- Seed 2026: `results/clean_revalidation/e1_rare_seed2026/run_manifest.json`, `results/clean_revalidation/e1_rare_seed2026/E1/e1_raw_results.csv`, `results/clean_revalidation/e1_rare_seed2026/E1/e1_per_class_metrics.csv`, `results/clean_revalidation/e1_rare_seed2026/E1/validation_selected_results.json`, `results/clean_revalidation/e1_rare_seed2026/kernels/kernel_diagnostics.json`, and `results/clean_revalidation/e1_rare_seed2026/E1/validation_sweep.csv`.
- Runner/config context: `scripts/run_clean_e1_pilot.py`, `src/clean_e1_runner.py`, and `configs/academic_rare_class_clean.yaml`.

**Important audit note:** The exact implementation’s manifest records that `config_declares_n_layers=2`, while the historical E1 runner does not pass the config kernel type through and calls the default fixed fidelity feature-state-map path. This follows the existing runner’s declared methodology; the report does not reinterpret that setting as a trainable quantum circuit.
