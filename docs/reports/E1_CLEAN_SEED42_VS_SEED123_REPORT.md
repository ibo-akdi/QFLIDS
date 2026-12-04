# E1 Clean Seed 42 vs Seed 123 — Rare-Class Comparison Report

## 1. Summary and run status

- Seed 42: `COMPLETED`, 11/11 primary models successful; run manifest `results/clean_revalidation/e1_rare_seed42/run_manifest.json`.
- Seed 123: `COMPLETED`, 11/11 primary models successful; run manifest `results/clean_revalidation/e1_rare_seed123/run_manifest.json`. Its output directory was already present from the completed run, so this comparison task did not launch or overwrite an experiment. The prior seed-123 report records the successful dry-run, source/artifact fingerprints and isolated execution.
- Both runs used `configs/academic_rare_class_clean.yaml`, the same configuration SHA-256 `af34dbcd9dccb96478b71326e4ca469f08882d7ff999eadd0ae6175f5a710cb1`, rare-class protocol and train/validation/test sizes 600/1,000/5,000.
- This report distinguishes fixed primary E1 settings from validation-selected QKSVM/PCA4 RBF-SVM results. Test metrics were computed after validation selection was frozen.

## 2. Configuration and data integrity

The clean artifact bundles were distinct by seed, with different sample and NPZ hashes, while retaining identical dimensions, ordered nine-class schema and support counts. Both manifests record zero cross-split overlaps. The clean loader’s within-split duplicate validation passed for each run. Both runs reference the same source CICIoT2023 train/validation/test CSV fingerprints; these are different samples from the same source data pool, not independent datasets. The source CSVs do not provide persistent event IDs, so sample disjointness does not establish event-level independence.

| Check | Seed 42 | Seed 123 |
|---|---|---|
| Manifest status | COMPLETED | COMPLETED |
| Config SHA-256 | `af34dbcd9dccb96478b71326e4ca469f08882d7ff999eadd0ae6175f5a710cb1` | `af34dbcd9dccb96478b71326e4ca469f08882d7ff999eadd0ae6175f5a710cb1` |
| Train / validation / test | 600/1000/5000 | 600/1000/5000 |
| Train–validation overlap | 0 | 0 |
| Train–test overlap | 0 | 0 |
| Validation–test overlap | 0 | 0 |
| Legacy cache used | False | False |

Train/test supports were the same in each sample: Benign: train 10, test 100, DDoS: train 356, test 2825, DoS: train 64, test 501, Mirai: train 30, test 300, Recon: train 50, test 453, Spoofing: train 20, test 200, Web: train 50, test 433, BruteForce: train 10, test 100, Malware: train 10, test 88. Malware test support is 88 (not 100) because the source support was insufficient; BruteForce and Malware each have only 10 training examples.

The same 11-model roster and baseline parameters were retained. Preprocessing was RobustScaler → PCA(4) → MinMaxScaler([0, π]), fit on training data only; validation/test received transform only. The limited validation grid for QKSVM and PCA4 RBF-SVM retained the same candidates and selection rule (validation Macro-F1, then Balanced Accuracy, then lower C).

## 3. Fixed primary model comparison

All values below are final test results from `E1/e1_raw_results.csv`. Differences are Seed 123 minus Seed 42.

| Model | Seed 42 Macro-F1 | Seed 123 Macro-F1 | Δ Macro-F1 | Seed 42 BA | Seed 123 BA | Δ BA |
|---|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.3648 | 0.3683 | +0.0035 | 0.3988 | 0.4081 | +0.0093 |
| ClassicalRBF_SVM | 0.0606 | 0.0559 | -0.0047 | 0.2327 | 0.2200 | -0.0127 |
| RandomForest | 0.5290 | 0.5463 | +0.0173 | 0.5292 | 0.5434 | +0.0142 |
| LightGBM | 0.5968 | 0.6753 | +0.0785 | 0.5893 | 0.6662 | +0.0768 |
| XGBoost | 0.5968 | 0.6455 | +0.0487 | 0.5889 | 0.6332 | +0.0443 |
| PCA4_LogisticRegression | 0.1818 | 0.1900 | +0.0082 | 0.2463 | 0.2325 | -0.0137 |
| PCA4_ClassicalRBF_SVM | 0.1404 | 0.1869 | +0.0465 | 0.2877 | 0.3014 | +0.0137 |
| PCA4_RandomForest | 0.5380 | 0.5211 | -0.0169 | 0.5319 | 0.5163 | -0.0156 |
| PCA4_LightGBM | 0.5297 | 0.4845 | -0.0452 | 0.5262 | 0.4870 | -0.0391 |
| PCA4_XGBoost | 0.5287 | 0.5010 | -0.0276 | 0.5184 | 0.4966 | -0.0218 |
| QKSVM_Centralized_Clean | 0.1255 | 0.2404 | +0.1149 | 0.2763 | 0.2823 | +0.0060 |

### Accuracy and weighted-F1 cross-check

| Model | Seed 42 Accuracy | Seed 123 Accuracy | Δ Accuracy | Seed 42 Weighted-F1 | Seed 123 Weighted-F1 |
|---|---:|---:|---:|---:|---:|
| LogisticRegression | 0.6450 | 0.6504 | +0.0054 | 0.6253 | 0.6287 |
| ClassicalRBF_SVM | 0.1222 | 0.1198 | -0.0024 | 0.0304 | 0.0291 |
| RandomForest | 0.8488 | 0.8436 | -0.0052 | 0.8351 | 0.8334 |
| LightGBM | 0.8778 | 0.8802 | +0.0024 | 0.8731 | 0.8789 |
| XGBoost | 0.8800 | 0.8708 | -0.0092 | 0.8723 | 0.8684 |
| PCA4_LogisticRegression | 0.5882 | 0.5924 | +0.0042 | 0.5051 | 0.5024 |
| PCA4_ClassicalRBF_SVM | 0.1402 | 0.1738 | +0.0336 | 0.0602 | 0.0946 |
| PCA4_RandomForest | 0.8214 | 0.8072 | -0.0142 | 0.8178 | 0.8049 |
| PCA4_LightGBM | 0.8156 | 0.7928 | -0.0228 | 0.8120 | 0.7909 |
| PCA4_XGBoost | 0.8198 | 0.8066 | -0.0132 | 0.8145 | 0.8012 |
| QKSVM_Centralized_Clean | 0.1372 | 0.6380 | +0.5008 | 0.0556 | 0.5529 |

### Model ordering and seed variation

The three strongest fixed primary rows by Macro-F1 were LightGBM, XGBoost, and Random Forest in both seeds, preserving that top-three order. The largest absolute Macro-F1 change was QKSVM: +0.1149 (0.1255→0.2404). Among classical models, LightGBM changed by +0.0785 and XGBoost by +0.0487. The QKSVM/PCA4 RBF-SVM ordering reversed: seed 42 QKSVM 0.1255 vs PCA4 RBF-SVM 0.1404; seed 123 QKSVM 0.2404 vs PCA4 RBF-SVM 0.1869. These are descriptive two-sample differences, not evidence of statistical significance.

## 4. Validation-selected SVM comparisons

Only QKSVM and PCA4 RBF-SVM receive this additional validation-selected comparison. Selection settings and validation scores come from each run manifest; test figures come from `validation_selected_results.json`.

| Model | Seed | Selected C | Class weight | Validation Macro-F1 | Validation BA | Test Accuracy | Test BA | Test Macro-F1 | Δ test Macro-F1 vs seed 42 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| QKSVM_IQP | 42 | 50 | none | 0.2243 | 0.2500 | 0.6518 | 0.2388 | 0.2095 | — |
| QKSVM_IQP | 123 | 50 | balanced | 0.3176 | 0.3361 | 0.6474 | 0.3037 | 0.2845 | +0.0750 |
| PCA4_RBF_SVM | 42 | 50 | none | 0.2321 | 0.2544 | 0.6602 | 0.2529 | 0.2239 | — |
| PCA4_RBF_SVM | 123 | 50 | balanced | 0.2980 | 0.3329 | 0.6496 | 0.2998 | 0.2756 | +0.0517 |

Selected C remained 50 for both models, but class-weight selection varied: both chose no class weights at seed 42; both chose balanced weights at seed 123. On selected test results, QKSVM was below PCA4 RBF-SVM at seed 42 (0.2095 vs 0.2239 Macro-F1) and slightly above it at seed 123 (0.2845 vs 0.2756). This reversal means neither two-seed comparison supports a consistent winner.

## 5. Rare-class and QKSVM class analysis

Each cell below is Recall / F1. Supports are the same across seeds: Benign 100, Web 433, BruteForce 100, Malware 88, DoS 501 and Mirai 300 in test; train supports are Benign 10, Web 50, BruteForce 10, Malware 10, DoS 64 and Mirai 30.

| Model | Benign 42 | Benign 123 | Web 42 | Web 123 | BruteForce 42 | BruteForce 123 | Malware 42 | Malware 123 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.4100 / 0.3320 | 0.4400 / 0.3212 | 0.2356 / 0.2632 | 0.4365 / 0.3659 | 0.2200 / 0.1401 | 0.0200 / 0.0253 | 0.3864 / 0.1206 | 0.3864 / 0.1456 |
| ClassicalRBF_SVM | 0.6200 / 0.1664 | 0.4800 / 0.1313 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.4700 / 0.1286 | 0.5000 / 0.1344 | 0.0000 / 0.0000 | 0.0000 / 0.0000 |
| RandomForest | 0.0700 / 0.1053 | 0.2200 / 0.2973 | 0.7898 / 0.6042 | 0.7252 / 0.5847 | 0.1000 / 0.1342 | 0.0200 / 0.0299 | 0.0000 / 0.0000 | 0.0455 / 0.0842 |
| LightGBM | 0.1800 / 0.2222 | 0.5500 / 0.5759 | 0.7667 / 0.6294 | 0.6513 / 0.6058 | 0.1200 / 0.1319 | 0.4200 / 0.4693 | 0.1364 / 0.1846 | 0.3295 / 0.3537 |
| XGBoost | 0.1700 / 0.2267 | 0.3700 / 0.4379 | 0.7875 / 0.6452 | 0.6166 / 0.5705 | 0.0600 / 0.0789 | 0.2100 / 0.2781 | 0.1364 / 0.1791 | 0.4091 / 0.4364 |
| PCA4_LogisticRegression | 0.5500 / 0.3754 | 0.4900 / 0.3245 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.4600 / 0.1259 | 0.0900 / 0.0698 | 0.0114 / 0.0130 | 0.2045 / 0.1101 |
| PCA4_ClassicalRBF_SVM | 0.4400 / 0.3894 | 0.4000 / 0.3187 | 0.0162 / 0.0311 | 0.4942 / 0.4587 | 0.4600 / 0.1388 | 0.3700 / 0.1555 | 0.4886 / 0.1558 | 0.2045 / 0.1434 |
| PCA4_RandomForest | 0.4000 / 0.3941 | 0.2100 / 0.2710 | 0.5982 / 0.5073 | 0.5289 / 0.4973 | 0.0700 / 0.0972 | 0.0800 / 0.0930 | 0.1136 / 0.1361 | 0.1705 / 0.1852 |
| PCA4_LightGBM | 0.4500 / 0.4737 | 0.1700 / 0.1809 | 0.5566 / 0.4913 | 0.4503 / 0.4478 | 0.0800 / 0.0994 | 0.0700 / 0.0745 | 0.0909 / 0.1013 | 0.1023 / 0.1161 |
| PCA4_XGBoost | 0.4300 / 0.4674 | 0.1800 / 0.2384 | 0.5427 / 0.4811 | 0.5450 / 0.4932 | 0.0800 / 0.0976 | 0.0400 / 0.0526 | 0.0682 / 0.0857 | 0.1250 / 0.1333 |
| QKSVM_Centralized_Clean | 0.3400 / 0.3317 | 0.4000 / 0.3077 | 0.0000 / 0.0000 | 0.7136 / 0.5103 | 0.5600 / 0.1560 | 0.1400 / 0.1065 | 0.4318 / 0.1479 | 0.1364 / 0.1143 |

### QKSVM DoS and Mirai

| Class | Train support | Test support | QKSVM seed 42 Recall / F1 | QKSVM seed 123 Recall / F1 |
|---|---:|---:|---:|---:|
| DoS | 64 | 501 | 0.9980 / 0.2430 | 0.0120 / 0.0229 |
| Mirai | 30 | 300 | 0.0033 / 0.0058 | 0.0100 / 0.0189 |

The QKSVM fixed-row Recall/F1 values changed as follows: Benign 0.3400/0.3317→0.4000/0.3077; Web 0.0000/0.0000→0.7136/0.5103; BruteForce 0.5600/0.1560→0.1400/0.1065; Malware 0.4318/0.1479→0.1364/0.1143. DoS and Mirai also remain difficult; see the table. The high variation for low-support classes should not be treated as a stable class-level estimate.

## 6. Kernel diagnostics

Values are from each run’s `kernels/kernel_diagnostics.json`.

| Diagnostic | Seed 42 | Seed 123 | Change (123−42) |
|---|---:|---:|---:|
| Entropy effective rank | 2.2144 | 2.2376 | +0.0232 |
| Participation-ratio effective rank | 1.5970 | 1.5530 | -0.0440 |
| Top-10 eigenvalue share | 99.4579% | 99.4381% | -0.0197 pp |
| Centered one-hot KTA | 0.4388 | 0.3795 | -0.0594 |
| Minimum eigenvalue | -2.538e-14 | -6.186e-14 | not meaningful near numerical zero |
| Train kernel time (s) | 3.8087 | 3.0424 | -0.7664 |
| Validation kernel time (s) | 9.5550 | 8.0183 | -1.5366 |
| Final test kernel time (s) | 31.9507 | 35.9373 | +3.9866 |

Both Gram matrices were symmetric, had unit diagonal, and passed PSD checks with only tiny negative eigenvalues within floating-point tolerance. Effective ranks and spectral concentration were similar across these two seeds; there is no evidence here that the seed-level QKSVM score changes were explained by a large effective-rank shift. Kernel/class-alignment proxy KTA decreased from 0.4388 to 0.3795; this descriptive value also does not establish causality.

## 7. Runtime and artifacts

- Whole-run wall time: seed 42 **99.50 s**; seed 123 **178.15 s**. These include preprocessing, model work and output; they are local software timings.
- Seed 42 output: `results/clean_revalidation/e1_rare_seed42/`.
- Seed 123 output: `results/clean_revalidation/e1_rare_seed123/`.
- Primary model metrics and confusion matrices: each run’s `E1/e1_raw_results.csv`.
- Per-class metrics: each run’s `E1/e1_per_class_metrics.csv`.
- Validation selections and selected test results: each run’s `run_manifest.json` and `E1/validation_selected_results.json`.

## 8. Scientific interpretation and limitations

1. **QKSVM consistency:** not consistent in magnitude or ordering against PCA4 RBF-SVM across these two samples. The fixed-setting QKSVM Macro-F1 rose by 0.1149, but that is seed/sample variation from only two draws, not a performance improvement claim. The validation-selected pair also changed ordering.
2. **Quantum advantage:** unsupported. QKSVM did not consistently outperform its PCA4 RBF-SVM comparison, and raw-feature classical tree models had substantially higher Macro-F1 in both seeds.
3. **PCA4:** dimension reduction had model-dependent effects. PCA4 RBF-SVM exceeded raw RBF-SVM in these rows, while PCA4 reduced scores versus raw features for the tree ensembles and logistic regression. This does not imply a universal PCA benefit.
4. **Rare labels:** difficulties persist, especially BruteForce and Malware with only 10 training examples; recall changes substantially across samples. Malware test support is 88.
5. **Statistical scope:** the two seeds are different samples from the same source corpus, not independent datasets. No significance test or broad superiority statement is justified from two seeds.
6. **Data integrity:** split row/fingerprint disjointness was checked; without stable source event IDs, event-level independence remains unverified.

## 9. Recommendation

The two-seed comparison shows meaningful sample sensitivity and a reversal in QKSVM vs PCA4 RBF-SVM ordering. If the purpose is to characterize clean rare-class E1 variability, a third seed (2026) would add useful descriptive evidence before broader claims. This is a recommendation only; seed 2026 was not run. Natural-prior E1 and E2–E9 were not run as part of this task.

## 10. Source files

- `E1_CLEAN_PILOT_RESULTS_REPORT.md` and `E1_CLEAN_RUNNER_READINESS_REPORT.md` (protocol/model context).
- `E1_CLEAN_RARE_SEED123_RESULTS_REPORT.md` (seed-123 run/preflight summary).
- `results/clean_revalidation/e1_rare_seed42/run_manifest.json`, `E1/e1_raw_results.csv`, `E1/e1_per_class_metrics.csv`, `E1/validation_selected_results.json`, `kernels/kernel_diagnostics.json`.
- `results/clean_revalidation/e1_rare_seed123/run_manifest.json`, `E1/e1_raw_results.csv`, `E1/e1_per_class_metrics.csv`, `E1/validation_selected_results.json`, `kernels/kernel_diagnostics.json`.
- `src/clean_e1_runner.py`, `scripts/run_clean_e1_pilot.py`, `configs/academic_rare_class_clean.yaml`.
