# E1 Clean Rare-Class Pilot Results Report

**Status: COMPLETED** — E1 rare-class, seed 42 only. The isolated runner exited successfully and its run manifest records `COMPLETED`. No other seed, protocol, E2–E9 experiment, or manuscript update was run.

## 1. Configuration and protocol

- Config: `configs/academic_rare_class_clean.yaml`; config SHA-256: `af34dbcd9dccb96478b71326e4ca469f08882d7ff999eadd0ae6175f5a710cb1`.
- Protocol/seed: `rare_class`, seed 42. Training/validation/test sizes: **600 / 1,000 / 5,000**, all 46 original feature columns before preprocessing.
- Clean split artifact hashes and source CSV fingerprints were rechecked by the preflight and are recorded in `results/clean_revalidation/e1_rare_seed42/run_manifest.json`. Cross-split content overlap: **0** for train–validation, train–test and validation–test.
- Test Malware support: **88** (the source could not supply the requested quota of 100). Train support is only 10 for both BruteForce and Malware.
- Class order: Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware.
- All 11 models used the same clean train/test partitions. Preprocessing was `RobustScaler → PCA(4) → MinMaxScaler([0, π])`, fitted on train only and applied to held-out splits by transform. The 4-D PCA representation is the comparison space for PCA4 baselines and QKSVM.
- QKSVM kernel matrices were recomputed in the isolated run; no legacy cache was used. Training Gram was symmetric, diagonal 1.0, PSD within numerical tolerance (minimum eigenvalue −2.54×10⁻¹⁴), effective rank (entropy) 2.214, participation ratio 1.597, and top-10 eigenvalue share 99.458%.

Exact command from the readiness report, run once after successful dry-run:

```powershell
.\.venv-py310\Scripts\python.exe scripts/run_clean_e1_pilot.py --config configs/academic_rare_class_clean.yaml --seed 42 --output results/clean_revalidation/e1_rare_seed42 --execute
```

## 2. Validation model selection

Only QKSVM and PCA4 RBF-SVM had a validation grid. The selection metric was validation Macro-F1; test data were not used for selection. Both selected `C=50`, `class_weight=none` (stored as null in the manifest). The selection values below are read from the validation sweep and run manifest. The JSON also records a fixed C=5/balanced comparison separately.

| Model | Selected C | Class weight | Validation Macro-F1 | Validation Balanced Accuracy |
|---|---:|---|---:|---:|
| QKSVM_IQP | 50 | none | 0.2243 | 0.2500 |
| PCA4_RBF_SVM | 50 | none | 0.2321 | 0.2544 |

Validation values are separated from final test metrics below. The selected test records are a post-selection final evaluation, not a tuning signal.

## 3. Final test comparison: all 11 primary models

Metrics are from `E1/e1_raw_results.csv`; each row status is `success`. Accuracy, Balanced Accuracy, Macro-F1, Weighted-F1, and measured model/runtime fields are reported as recorded. “Model total sec” is the per-row total recorded by the metrics helper; overall wall-clock runtime is reported in Section 8.

| Model | Accuracy | Balanced Acc. | Macro-Precision | Macro-Recall | Macro-F1 | Weighted-F1 | Model total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.6450 | 0.3988 | 0.3972 | 0.3988 | 0.3648 | 0.6253 | 4.09 |
| ClassicalRBF_SVM | 0.1222 | 0.2327 | 0.0617 | 0.2327 | 0.0606 | 0.0304 | 1.41 |
| RandomForest | 0.8488 | 0.5292 | 0.5693 | 0.5292 | 0.5290 | 0.8351 | 0.47 |
| LightGBM | 0.8778 | 0.5893 | 0.6202 | 0.5893 | 0.5968 | 0.8731 | 1.83 |
| XGBoost | 0.8800 | 0.5889 | 0.6267 | 0.5889 | 0.5968 | 0.8723 | 18.04 |
| PCA4_LogisticRegression | 0.5882 | 0.2463 | 0.1934 | 0.2463 | 0.1818 | 0.5051 | 0.12 |
| PCA4_ClassicalRBF_SVM | 0.1402 | 0.2877 | 0.3367 | 0.2877 | 0.1404 | 0.0602 | 1.00 |
| PCA4_RandomForest | 0.8214 | 0.5319 | 0.5586 | 0.5319 | 0.5380 | 0.8178 | 0.40 |
| PCA4_LightGBM | 0.8156 | 0.5262 | 0.5374 | 0.5262 | 0.5297 | 0.8120 | 1.92 |
| PCA4_XGBoost | 0.8198 | 0.5184 | 0.5455 | 0.5184 | 0.5287 | 0.8145 | 8.07 |
| QKSVM_Centralized_Clean | 0.1372 | 0.2763 | 0.2050 | 0.2763 | 0.1255 | 0.0556 | 35.93 |

The highest Macro-F1 among these fixed E1 primary rows was raw LightGBM (0.5968), closely followed by raw XGBoost (0.5968 when rounded to four decimals). QKSVM’s fixed comparison row scored Macro-F1 0.1255; the validation-selected QKSVM result is reported separately in Section 5. This single-seed, rare-class result does not establish general performance.

## 4. Per-class test metrics

The table gives precision, recall, F1, and support for all nine classes for every model. Values come from `E1/e1_per_class_metrics.csv`; support is identical across models because the same test rows were used.

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| LogisticRegression | Benign | 0.2789 | 0.4100 | 0.3320 | 100 |
| LogisticRegression | DDoS | 0.8367 | 0.9211 | 0.8768 | 2825 |
| LogisticRegression | DoS | 0.4486 | 0.0958 | 0.1579 | 501 |
| LogisticRegression | Mirai | 0.9666 | 0.9633 | 0.9649 | 300 |
| LogisticRegression | Recon | 0.1830 | 0.0618 | 0.0924 | 453 |
| LogisticRegression | Spoofing | 0.3882 | 0.2950 | 0.3352 | 200 |
| LogisticRegression | Web | 0.2982 | 0.2356 | 0.2632 | 433 |
| LogisticRegression | BruteForce | 0.1028 | 0.2200 | 0.1401 | 100 |
| LogisticRegression | Malware | 0.0714 | 0.3864 | 0.1206 | 88 |
| ClassicalRBF_SVM | Benign | 0.0961 | 0.6200 | 0.1664 | 100 |
| ClassicalRBF_SVM | DDoS | 0.0000 | 0.0000 | 0.0000 | 2825 |
| ClassicalRBF_SVM | DoS | 0.1346 | 0.9980 | 0.2371 | 501 |
| ClassicalRBF_SVM | Mirai | 0.2500 | 0.0067 | 0.0130 | 300 |
| ClassicalRBF_SVM | Recon | 0.0000 | 0.0000 | 0.0000 | 453 |
| ClassicalRBF_SVM | Spoofing | 0.0000 | 0.0000 | 0.0000 | 200 |
| ClassicalRBF_SVM | Web | 0.0000 | 0.0000 | 0.0000 | 433 |
| ClassicalRBF_SVM | BruteForce | 0.0745 | 0.4700 | 0.1286 | 100 |
| ClassicalRBF_SVM | Malware | 0.0000 | 0.0000 | 0.0000 | 88 |
| RandomForest | Benign | 0.2121 | 0.0700 | 0.1053 | 100 |
| RandomForest | DDoS | 0.9748 | 0.9876 | 0.9812 | 2825 |
| RandomForest | DoS | 0.9689 | 0.9321 | 0.9502 | 501 |
| RandomForest | Mirai | 0.9933 | 0.9833 | 0.9883 | 300 |
| RandomForest | Recon | 0.5524 | 0.6049 | 0.5774 | 453 |
| RandomForest | Spoofing | 0.7284 | 0.2950 | 0.4199 | 200 |
| RandomForest | Web | 0.4893 | 0.7898 | 0.6042 | 433 |
| RandomForest | BruteForce | 0.2041 | 0.1000 | 0.1342 | 100 |
| RandomForest | Malware | 0.0000 | 0.0000 | 0.0000 | 88 |
| LightGBM | Benign | 0.2903 | 0.1800 | 0.2222 | 100 |
| LightGBM | DDoS | 0.9961 | 0.9989 | 0.9975 | 2825 |
| LightGBM | DoS | 0.9940 | 0.9980 | 0.9960 | 501 |
| LightGBM | Mirai | 0.9931 | 0.9633 | 0.9780 | 300 |
| LightGBM | Recon | 0.7683 | 0.6954 | 0.7300 | 453 |
| LightGBM | Spoofing | 0.5742 | 0.4450 | 0.5014 | 200 |
| LightGBM | Web | 0.5338 | 0.7667 | 0.6294 | 433 |
| LightGBM | BruteForce | 0.1463 | 0.1200 | 0.1319 | 100 |
| LightGBM | Malware | 0.2857 | 0.1364 | 0.1846 | 88 |
| XGBoost | Benign | 0.3400 | 0.1700 | 0.2267 | 100 |
| XGBoost | DDoS | 0.9905 | 0.9961 | 0.9933 | 2825 |
| XGBoost | DoS | 1.0000 | 0.9980 | 0.9990 | 501 |
| XGBoost | Mirai | 1.0000 | 0.9700 | 0.9848 | 300 |
| XGBoost | Recon | 0.7109 | 0.7219 | 0.7163 | 453 |
| XGBoost | Spoofing | 0.6765 | 0.4600 | 0.5476 | 200 |
| XGBoost | Web | 0.5465 | 0.7875 | 0.6452 | 433 |
| XGBoost | BruteForce | 0.1154 | 0.0600 | 0.0789 | 100 |
| XGBoost | Malware | 0.2609 | 0.1364 | 0.1791 | 88 |
| PCA4_LogisticRegression | Benign | 0.2850 | 0.5500 | 0.3754 | 100 |
| PCA4_LogisticRegression | DDoS | 0.7349 | 0.9735 | 0.8375 | 2825 |
| PCA4_LogisticRegression | DoS | 0.0000 | 0.0000 | 0.0000 | 501 |
| PCA4_LogisticRegression | Mirai | 0.0000 | 0.0000 | 0.0000 | 300 |
| PCA4_LogisticRegression | Recon | 0.2410 | 0.1766 | 0.2038 | 453 |
| PCA4_LogisticRegression | Spoofing | 0.3913 | 0.0450 | 0.0807 | 200 |
| PCA4_LogisticRegression | Web | 0.0000 | 0.0000 | 0.0000 | 433 |
| PCA4_LogisticRegression | BruteForce | 0.0729 | 0.4600 | 0.1259 | 100 |
| PCA4_LogisticRegression | Malware | 0.0152 | 0.0114 | 0.0130 | 88 |
| PCA4_ClassicalRBF_SVM | Benign | 0.3492 | 0.4400 | 0.3894 | 100 |
| PCA4_ClassicalRBF_SVM | DDoS | 1.0000 | 0.0007 | 0.0014 | 2825 |
| PCA4_ClassicalRBF_SVM | DoS | 0.1353 | 1.0000 | 0.2383 | 501 |
| PCA4_ClassicalRBF_SVM | Mirai | 0.0000 | 0.0000 | 0.0000 | 300 |
| PCA4_ClassicalRBF_SVM | Recon | 0.4471 | 0.0839 | 0.1413 | 453 |
| PCA4_ClassicalRBF_SVM | Spoofing | 0.5128 | 0.1000 | 0.1674 | 200 |
| PCA4_ClassicalRBF_SVM | Web | 0.4118 | 0.0162 | 0.0311 | 433 |
| PCA4_ClassicalRBF_SVM | BruteForce | 0.0817 | 0.4600 | 0.1388 | 100 |
| PCA4_ClassicalRBF_SVM | Malware | 0.0927 | 0.4886 | 0.1558 | 88 |
| PCA4_RandomForest | Benign | 0.3883 | 0.4000 | 0.3941 | 100 |
| PCA4_RandomForest | DDoS | 0.9698 | 0.9759 | 0.9728 | 2825 |
| PCA4_RandomForest | DoS | 0.9745 | 0.9142 | 0.9434 | 501 |
| PCA4_RandomForest | Mirai | 0.9747 | 0.9000 | 0.9359 | 300 |
| PCA4_RandomForest | Recon | 0.5089 | 0.5651 | 0.5356 | 453 |
| PCA4_RandomForest | Spoofing | 0.4425 | 0.2500 | 0.3195 | 200 |
| PCA4_RandomForest | Web | 0.4405 | 0.5982 | 0.5073 | 433 |
| PCA4_RandomForest | BruteForce | 0.1591 | 0.0700 | 0.0972 | 100 |
| PCA4_RandomForest | Malware | 0.1695 | 0.1136 | 0.1361 | 88 |
| PCA4_LightGBM | Benign | 0.5000 | 0.4500 | 0.4737 | 100 |
| PCA4_LightGBM | DDoS | 0.9734 | 0.9851 | 0.9792 | 2825 |
| PCA4_LightGBM | DoS | 0.9559 | 0.9082 | 0.9314 | 501 |
| PCA4_LightGBM | Mirai | 0.8900 | 0.9167 | 0.9031 | 300 |
| PCA4_LightGBM | Recon | 0.4988 | 0.4481 | 0.4721 | 453 |
| PCA4_LightGBM | Spoofing | 0.3333 | 0.3000 | 0.3158 | 200 |
| PCA4_LightGBM | Web | 0.4398 | 0.5566 | 0.4913 | 433 |
| PCA4_LightGBM | BruteForce | 0.1311 | 0.0800 | 0.0994 | 100 |
| PCA4_LightGBM | Malware | 0.1143 | 0.0909 | 0.1013 | 88 |
| PCA4_XGBoost | Benign | 0.5119 | 0.4300 | 0.4674 | 100 |
| PCA4_XGBoost | DDoS | 0.9666 | 0.9922 | 0.9792 | 2825 |
| PCA4_XGBoost | DoS | 0.9831 | 0.9261 | 0.9538 | 501 |
| PCA4_XGBoost | Mirai | 0.9496 | 0.8800 | 0.9135 | 300 |
| PCA4_XGBoost | Recon | 0.4967 | 0.5011 | 0.4989 | 453 |
| PCA4_XGBoost | Spoofing | 0.3289 | 0.2450 | 0.2808 | 200 |
| PCA4_XGBoost | Web | 0.4320 | 0.5427 | 0.4811 | 433 |
| PCA4_XGBoost | BruteForce | 0.1250 | 0.0800 | 0.0976 | 100 |
| PCA4_XGBoost | Malware | 0.1154 | 0.0682 | 0.0857 | 88 |
| QKSVM_Centralized_Clean | Benign | 0.3238 | 0.3400 | 0.3317 | 100 |
| QKSVM_Centralized_Clean | DDoS | 0.6000 | 0.0021 | 0.0042 | 2825 |
| QKSVM_Centralized_Clean | DoS | 0.1384 | 0.9980 | 0.2430 | 501 |
| QKSVM_Centralized_Clean | Mirai | 0.0227 | 0.0033 | 0.0058 | 300 |
| QKSVM_Centralized_Clean | Recon | 0.3109 | 0.0817 | 0.1294 | 453 |
| QKSVM_Centralized_Clean | Spoofing | 0.2692 | 0.0700 | 0.1111 | 200 |
| QKSVM_Centralized_Clean | Web | 0.0000 | 0.0000 | 0.0000 | 433 |
| QKSVM_Centralized_Clean | BruteForce | 0.0906 | 0.5600 | 0.1560 | 100 |
| QKSVM_Centralized_Clean | Malware | 0.0892 | 0.4318 | 0.1479 | 88 |

### Selected rare-class recalls

Quick reference for the classes of particular concern (all are also included in the full table above):

| Model | Benign (n=100) | Web (n=433) | BruteForce (n=100) | Malware (n=88) |
|---|---:|---:|---:|---:|
| LogisticRegression | 0.4100 / 0.3320 | 0.2356 / 0.2632 | 0.2200 / 0.1401 | 0.3864 / 0.1206 |
| ClassicalRBF_SVM | 0.6200 / 0.1664 | 0.0000 / 0.0000 | 0.4700 / 0.1286 | 0.0000 / 0.0000 |
| RandomForest | 0.0700 / 0.1053 | 0.7898 / 0.6042 | 0.1000 / 0.1342 | 0.0000 / 0.0000 |
| LightGBM | 0.1800 / 0.2222 | 0.7667 / 0.6294 | 0.1200 / 0.1319 | 0.1364 / 0.1846 |
| XGBoost | 0.1700 / 0.2267 | 0.7875 / 0.6452 | 0.0600 / 0.0789 | 0.1364 / 0.1791 |
| PCA4_LogisticRegression | 0.5500 / 0.3754 | 0.0000 / 0.0000 | 0.4600 / 0.1259 | 0.0114 / 0.0130 |
| PCA4_ClassicalRBF_SVM | 0.4400 / 0.3894 | 0.0162 / 0.0311 | 0.4600 / 0.1388 | 0.4886 / 0.1558 |
| PCA4_RandomForest | 0.4000 / 0.3941 | 0.5982 / 0.5073 | 0.0700 / 0.0972 | 0.1136 / 0.1361 |
| PCA4_LightGBM | 0.4500 / 0.4737 | 0.5566 / 0.4913 | 0.0800 / 0.0994 | 0.0909 / 0.1013 |
| PCA4_XGBoost | 0.4300 / 0.4674 | 0.5427 / 0.4811 | 0.0800 / 0.0976 | 0.0682 / 0.0857 |
| QKSVM_Centralized_Clean | 0.3400 / 0.3317 | 0.0000 / 0.0000 | 0.5600 / 0.1560 | 0.4318 / 0.1479 |

Each cell above is `Recall / F1`. The low training support for BruteForce and Malware (10 each) constrains interpretation; performance for these labels is especially uncertain. Confusion matrices for all 11 models are serialized in the `confusion_matrix` column of `E1/e1_raw_results.csv`.

## 5. QKSVM and PCA4 RBF-SVM

### Fixed E1 settings (part of the 11-model comparison)

| Model | C | Class weight | Accuracy | Balanced Acc. | Macro-F1 |
|---|---:|---|---:|---:|---:|
| QKSVM_Centralized_Clean | 5 | balanced | 0.1372 | 0.2763 | 0.1255 |
| PCA4_ClassicalRBF_SVM | 5 | balanced | 0.1402 | 0.2877 | 0.1404 |

### Validation-selected settings (separate diagnostic comparison)

| Model | C | Class weight | Test Accuracy | Test Balanced Acc. | Test Macro-F1 |
|---|---:|---|---:|---:|---:|
| QKSVM_IQP | 50 | none | 0.6518 | 0.2388 | 0.2095 |
| PCA4_RBF_SVM | 50 | none | 0.6602 | 0.2529 | 0.2239 |

### Per-class metrics for the validation-selected SVMs

The following additional rows are the selected C=50/no-class-weight test predictions saved after selection.

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| QKSVM_IQP (selected) | Benign | 0.4000 | 0.1200 | 0.1846 | 100 |
| QKSVM_IQP (selected) | DDoS | 0.7513 | 0.9986 | 0.8574 | 2825 |
| QKSVM_IQP (selected) | DoS | 0.0000 | 0.0000 | 0.0000 | 501 |
| QKSVM_IQP (selected) | Mirai | 0.0000 | 0.0000 | 0.0000 | 300 |
| QKSVM_IQP (selected) | Recon | 0.2986 | 0.1391 | 0.1898 | 453 |
| QKSVM_IQP (selected) | Spoofing | 0.3111 | 0.0700 | 0.1143 | 200 |
| QKSVM_IQP (selected) | Web | 0.3703 | 0.8014 | 0.5066 | 433 |
| QKSVM_IQP (selected) | BruteForce | 0.0909 | 0.0200 | 0.0328 | 100 |
| QKSVM_IQP (selected) | Malware | 0.0000 | 0.0000 | 0.0000 | 88 |
| PCA4_RBF_SVM (selected) | Benign | 0.2979 | 0.1400 | 0.1905 | 100 |
| PCA4_RBF_SVM (selected) | DDoS | 0.7659 | 0.9961 | 0.8660 | 2825 |
| PCA4_RBF_SVM (selected) | DoS | 0.0000 | 0.0000 | 0.0000 | 501 |
| PCA4_RBF_SVM (selected) | Mirai | 0.0000 | 0.0000 | 0.0000 | 300 |
| PCA4_RBF_SVM (selected) | Recon | 0.3559 | 0.2318 | 0.2807 | 453 |
| PCA4_RBF_SVM (selected) | Spoofing | 0.3939 | 0.0650 | 0.1116 | 200 |
| PCA4_RBF_SVM (selected) | Web | 0.3773 | 0.8129 | 0.5154 | 433 |
| PCA4_RBF_SVM (selected) | BruteForce | 0.1765 | 0.0300 | 0.0513 | 100 |
| PCA4_RBF_SVM (selected) | Malware | 0.0000 | 0.0000 | 0.0000 | 88 |

The validation-selected QKSVM did **not** outperform the validation-selected PCA4 RBF-SVM on this test split: Macro-F1 0.2095 versus 0.2239 and Balanced Accuracy 0.2388 versus 0.2529. At fixed C=5/balanced, QKSVM Macro-F1 was 0.1255 versus 0.1404 for PCA4 RBF-SVM. These results show no QKSVM advantage in this clean pilot.

## 6. Rare-class interpretation

Across the primary rows, recall varies sharply by class and model. QKSVM fixed-setting recalls were Benign 0.34, Web 0.00, BruteForce 0.56, Malware 0.43. The validation-selected QKSVM instead had zero recall for DoS, Mirai and Malware, with BruteForce recall 0.02; the validation-selected PCA4 RBF-SVM also had zero recall for DoS, Mirai and Malware, with BruteForce recall 0.03. This shows that validation Macro-F1 selection did not preserve recall for every rare label on the held-out test split. For BruteForce and Malware, training support is 10 each, and Malware test support is 88. These are descriptive estimates from one rare-class seed, not robust population estimates.

## 7. Historical E1 reference comparison

The historical rare-class seed-42 output was read from `results/academic_e1_rare_class_seed42_20261019/E1/e1_raw_results.csv` and its historical validation-selection file. It is shown as a reference only. Historical and clean samples are not identical, the clean run enforces content-disjoint splits, and class support differs (historical test DDoS 2,824/Malware 89; clean test DDoS 2,825/Malware 88). Therefore changes cannot be attributed solely to leakage remediation.

| Model | Historical Macro-F1 | Clean Macro-F1 | Difference (clean−historical) | Historical BA | Clean BA |
|---|---:|---:|---:|---:|---:|
| LogisticRegression | 0.3756 | 0.3648 | -0.0108 | 0.3986 | 0.3988 |
| ClassicalRBF_SVM | 0.1257 | 0.0606 | -0.0651 | 0.2211 | 0.2327 |
| RandomForest | 0.5942 | 0.5290 | -0.0652 | 0.5791 | 0.5292 |
| LightGBM | 0.7237 | 0.5968 | -0.1269 | 0.7048 | 0.5893 |
| XGBoost | 0.6829 | 0.5968 | -0.0862 | 0.6607 | 0.5889 |
| PCA4_LogisticRegression | 0.1873 | 0.1818 | -0.0054 | 0.2472 | 0.2463 |
| PCA4_ClassicalRBF_SVM | 0.2456 | 0.1404 | -0.1052 | 0.2858 | 0.2877 |
| PCA4_RandomForest | 0.5134 | 0.5380 | +0.0246 | 0.5110 | 0.5319 |
| PCA4_LightGBM | 0.5105 | 0.5297 | +0.0192 | 0.5164 | 0.5262 |
| PCA4_XGBoost | 0.5051 | 0.5287 | +0.0236 | 0.5007 | 0.5184 |
| QKSVM_Centralized_Clean | 0.2683 | 0.1255 | -0.1429 | 0.2964 | 0.2763 |

Historical fixed-setting QKSVM Macro-F1 was 0.2683 versus 0.1255 in the clean sample; historical PCA4 RBF-SVM was 0.2456 versus 0.1404 clean. For validation-selected settings, historical test Macro-F1 was 0.3039 (QKSVM) and 0.2916 (PCA4 RBF-SVM); clean was 0.2095 and 0.2239, respectively. Hyperparameter selection also differs: historical selected C=50 with balanced class weights, whereas this clean run selected C=50 with no class weights. Sample differences and this selected weight difference prevent interpreting these deltas as a causal estimate of the effect of removing overlap.

## 8. Computation cost and artifacts

- Overall runner wall-clock time: **99.50 s** (manifest timestamps 2026-10-28T10:07:33Z to 2026-10-28T10:09:13Z).
- Kernel construction: train **3.81 s**, validation **9.55 s**, final test **31.95 s**; total kernel time **45.31 s**.
- Per-model training/inference/total timings are in `E1/e1_raw_results.csv`. These are local software-run measurements, not hardware/network benchmarks.
- Run status: `COMPLETED`; primary result rows: 11/11 successful.
- Output files include `run_manifest.json`, `E1/e1_raw_results.csv`, `E1/table_model_comparison.csv`, `E1/e1_per_class_metrics.csv`, `E1/validation_sweep.csv`, `E1/validation_selected_results.json`, kernel matrices/diagnostics and the clean-run fitted preprocessing artifact.

## 9. Scientific limitations and next step

This is one seed, one rare-class protocol, and one 600/1,000/5,000 split. Rare-class sampling changes the class distribution and does not represent the natural-prior E1 task. Malware had only 10 training examples and 88 test examples; BruteForce also had 10 training examples. No quantum advantage is demonstrated: in the selected comparison PCA4 RBF-SVM scored higher, and raw classical tree ensembles were substantially stronger. The historical-vs-clean comparison is non-identical and cannot isolate a leakage effect. Event-level independence cannot be established without persistent source event IDs, even though the clean sample fingerprint overlap is zero.

Recommended next step: review this completed pilot and decide whether to authorize a separate clean natural-prior E1 or additional clean rare-class seeds. No such run was started here.

## Source files

- `E1_CLEAN_RUNNER_READINESS_REPORT.md` (approved exact command and preflight protocol).
- `results/clean_data_validation/rare_class/seed_42/manifest.json` and the three clean NPZ artifacts (identity/support verification).
- `results/clean_revalidation/e1_rare_seed42/run_manifest.json` (run status, config/source/artifact hashes, timings, selections).
- `results/clean_revalidation/e1_rare_seed42/E1/e1_raw_results.csv` (primary model metrics and confusion matrices).
- `results/clean_revalidation/e1_rare_seed42/E1/e1_per_class_metrics.csv` (class-wise metrics).
- `results/clean_revalidation/e1_rare_seed42/E1/validation_sweep.csv` and `validation_selected_results.json` (validation selection and post-selection comparison).
- `results/clean_revalidation/e1_rare_seed42/kernels/kernel_diagnostics.json` (kernel diagnostics and computation time).
- Historical reference only: `results/academic_e1_rare_class_seed42_20261019/e1_manifest.json`, `E1/e1_raw_results.csv`, `E1/validation_selected_results.json`.
