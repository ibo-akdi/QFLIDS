# E1 Clean Rare-Class Seed 123 Results Report

**Status: COMPLETED.** Only E1 rare-class seed 123 was executed. The run manifest records `COMPLETED`, and all 11 primary model rows have status `success`. Seed 42 results were read for comparison and were not modified. No seed 2026, natural-prior protocol, E2–E9 experiment, or manuscript edit was performed.

## 1. Run configuration and data integrity

- Configuration: `configs/academic_rare_class_clean.yaml`; protocol `rare_class`; seed **123**; train/validation/test **600/1,000/5,000**, 46 raw features. Config SHA-256: `af34dbcd9dccb96478b71326e4ca469f08882d7ff999eadd0ae6175f5a710cb1`.
- Clean artifacts: `results/clean_data_validation/rare_class/seed_123/{train,validation,test}.npz` plus `manifest.json`. Preflight verified source CSV SHA-256 values, artifact and sample fingerprints, ordered feature schema, raw-label supports, and seed/protocol identity.
- Split checks passed with zero train–validation, train–test, and validation–test overlap. The loader’s within-split duplicate checks also passed.
- Train supports: Benign 10, DDoS 356, DoS 64, Mirai 30, Recon 50, Spoofing 20, Web 50, BruteForce 10, Malware 10.
- Validation supports: Benign 20, DDoS 546, DoS 94, Mirai 60, Recon 100, Spoofing 40, Web 100, BruteForce 20, Malware 20.
- Test supports: Benign 100, DDoS 2825, DoS 501, Mirai 300, Recon 453, Spoofing 200, Web 433, BruteForce 100, Malware 88. Malware test support is **88**, below the requested quota of 100 because the source support was limited; BruteForce and Malware each have only 10 training examples.
- The same 11-model roster and fixed baseline settings used for seed 42 were retained. `RobustScaler → PCA(4) → MinMaxScaler([0, π])` was fitted using the 600 training rows; validation/test were transform-only. QKSVM and PCA4 RBF-SVM model selection used validation Macro-F1, then validation Balanced Accuracy, then lower C; test was excluded from selection.
- The runner was minimally extended to allow this explicitly requested seed in addition to seed 42; it still rejects seed 2026. Focused tests: **12 passed**. Full regression suite: **181 passed, 1 existing sklearn warning**.
- Before execution, seed-42 run-manifest and primary/per-class result hashes matched their recorded pre-run values; seed-123 output path did not exist.

Exact execution command:

```powershell
./.venv-py310/Scripts/python.exe scripts/run_clean_e1_pilot.py --config configs/academic_rare_class_clean.yaml --seed 123 --output results/clean_revalidation/e1_rare_seed123 --execute
```

## 2. Model results on the seed-123 test split

The following are the 11 fixed primary comparison rows. Metrics are from `E1/e1_raw_results.csv`; all rows completed successfully. Per-row total seconds are recorded model timings; whole-run time is shown in Section 8.

| Model | Accuracy | Balanced Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | Weighted-F1 | Model total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.6504 | 0.4081 | 0.4033 | 0.4081 | 0.3683 | 0.6287 | 5.36 |
| ClassicalRBF_SVM | 0.1198 | 0.2200 | 0.0320 | 0.2200 | 0.0559 | 0.0291 | 1.71 |
| RandomForest | 0.8436 | 0.5434 | 0.6161 | 0.5434 | 0.5463 | 0.8334 | 0.57 |
| LightGBM | 0.8802 | 0.6662 | 0.6880 | 0.6662 | 0.6753 | 0.8789 | 51.09 |
| XGBoost | 0.8708 | 0.6332 | 0.6698 | 0.6332 | 0.6455 | 0.8684 | 36.22 |
| PCA4_LogisticRegression | 0.5924 | 0.2325 | 0.1854 | 0.2325 | 0.1900 | 0.5024 | 0.12 |
| PCA4_ClassicalRBF_SVM | 0.1738 | 0.3014 | 0.3413 | 0.3014 | 0.1869 | 0.0946 | 1.14 |
| PCA4_RandomForest | 0.8072 | 0.5163 | 0.5355 | 0.5163 | 0.5211 | 0.8049 | 0.79 |
| PCA4_LightGBM | 0.7928 | 0.4870 | 0.4860 | 0.4870 | 0.4845 | 0.7909 | 2.64 |
| PCA4_XGBoost | 0.8066 | 0.4966 | 0.5161 | 0.4966 | 0.5010 | 0.8012 | 8.43 |
| QKSVM_Centralized_Clean | 0.6380 | 0.2823 | 0.3051 | 0.2823 | 0.2404 | 0.5529 | 39.20 |

LightGBM had the highest primary Macro-F1 (**0.6753**) in this seed; this is descriptive of one rare-class split and not a generalization or superiority claim.

## 3. Per-class test metrics

Precision, Recall, F1, and support for each of the nine fixed labels are shown below for all 11 primary models. The confusion matrix for each model is serialized in the `confusion_matrix` field of the raw results CSV.

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| LogisticRegression | Benign | 0.2529 | 0.4400 | 0.3212 | 100 |
| LogisticRegression | DDoS | 0.8362 | 0.8910 | 0.8627 | 2825 |
| LogisticRegression | DoS | 0.4167 | 0.0299 | 0.0559 | 501 |
| LogisticRegression | Mirai | 0.8909 | 0.9800 | 0.9333 | 300 |
| LogisticRegression | Recon | 0.3581 | 0.2340 | 0.2830 | 453 |
| LogisticRegression | Spoofing | 0.4359 | 0.2550 | 0.3218 | 200 |
| LogisticRegression | Web | 0.3150 | 0.4365 | 0.3659 | 433 |
| LogisticRegression | BruteForce | 0.0345 | 0.0200 | 0.0253 | 100 |
| LogisticRegression | Malware | 0.0897 | 0.3864 | 0.1456 | 88 |
| ClassicalRBF_SVM | Benign | 0.0761 | 0.4800 | 0.1313 | 100 |
| ClassicalRBF_SVM | DDoS | 0.0000 | 0.0000 | 0.0000 | 2825 |
| ClassicalRBF_SVM | DoS | 0.1345 | 1.0000 | 0.2371 | 501 |
| ClassicalRBF_SVM | Mirai | 0.0000 | 0.0000 | 0.0000 | 300 |
| ClassicalRBF_SVM | Recon | 0.0000 | 0.0000 | 0.0000 | 453 |
| ClassicalRBF_SVM | Spoofing | 0.0000 | 0.0000 | 0.0000 | 200 |
| ClassicalRBF_SVM | Web | 0.0000 | 0.0000 | 0.0000 | 433 |
| ClassicalRBF_SVM | BruteForce | 0.0776 | 0.5000 | 0.1344 | 100 |
| ClassicalRBF_SVM | Malware | 0.0000 | 0.0000 | 0.0000 | 88 |
| RandomForest | Benign | 0.4583 | 0.2200 | 0.2973 | 100 |
| RandomForest | DDoS | 0.9696 | 0.9827 | 0.9761 | 2825 |
| RandomForest | DoS | 0.9322 | 0.8782 | 0.9044 | 501 |
| RandomForest | Mirai | 0.9801 | 0.9867 | 0.9834 | 300 |
| RandomForest | Recon | 0.6157 | 0.6225 | 0.6191 | 453 |
| RandomForest | Spoofing | 0.4686 | 0.4100 | 0.4373 | 200 |
| RandomForest | Web | 0.4899 | 0.7252 | 0.5847 | 433 |
| RandomForest | BruteForce | 0.0588 | 0.0200 | 0.0299 | 100 |
| RandomForest | Malware | 0.5714 | 0.0455 | 0.0842 | 88 |
| LightGBM | Benign | 0.6044 | 0.5500 | 0.5759 | 100 |
| LightGBM | DDoS | 0.9954 | 0.9979 | 0.9966 | 2825 |
| LightGBM | DoS | 1.0000 | 0.9840 | 0.9920 | 501 |
| LightGBM | Mirai | 0.9286 | 0.9533 | 0.9408 | 300 |
| LightGBM | Recon | 0.6843 | 0.6843 | 0.6843 | 453 |
| LightGBM | Spoofing | 0.5000 | 0.4250 | 0.4595 | 200 |
| LightGBM | Web | 0.5663 | 0.6513 | 0.6058 | 433 |
| LightGBM | BruteForce | 0.5316 | 0.4200 | 0.4693 | 100 |
| LightGBM | Malware | 0.3816 | 0.3295 | 0.3537 | 88 |
| XGBoost | Benign | 0.5362 | 0.3700 | 0.4379 | 100 |
| XGBoost | DDoS | 0.9940 | 0.9950 | 0.9945 | 2825 |
| XGBoost | DoS | 0.9920 | 0.9920 | 0.9920 | 501 |
| XGBoost | Mirai | 0.9567 | 0.9567 | 0.9567 | 300 |
| XGBoost | Recon | 0.6232 | 0.6645 | 0.6432 | 453 |
| XGBoost | Spoofing | 0.5160 | 0.4850 | 0.5000 | 200 |
| XGBoost | Web | 0.5308 | 0.6166 | 0.5705 | 433 |
| XGBoost | BruteForce | 0.4118 | 0.2100 | 0.2781 | 100 |
| XGBoost | Malware | 0.4675 | 0.4091 | 0.4364 | 88 |
| PCA4_LogisticRegression | Benign | 0.2426 | 0.4900 | 0.3245 | 100 |
| PCA4_LogisticRegression | DDoS | 0.7072 | 0.9738 | 0.8194 | 2825 |
| PCA4_LogisticRegression | DoS | 0.0000 | 0.0000 | 0.0000 | 501 |
| PCA4_LogisticRegression | Mirai | 0.0000 | 0.0000 | 0.0000 | 300 |
| PCA4_LogisticRegression | Recon | 0.2912 | 0.2693 | 0.2798 | 453 |
| PCA4_LogisticRegression | Spoofing | 0.2955 | 0.0650 | 0.1066 | 200 |
| PCA4_LogisticRegression | Web | 0.0000 | 0.0000 | 0.0000 | 433 |
| PCA4_LogisticRegression | BruteForce | 0.0570 | 0.0900 | 0.0698 | 100 |
| PCA4_LogisticRegression | Malware | 0.0753 | 0.2045 | 0.1101 | 88 |
| PCA4_ClassicalRBF_SVM | Benign | 0.2649 | 0.4000 | 0.3187 | 100 |
| PCA4_ClassicalRBF_SVM | DDoS | 0.5000 | 0.0014 | 0.0028 | 2825 |
| PCA4_ClassicalRBF_SVM | DoS | 0.1355 | 0.9980 | 0.2386 | 501 |
| PCA4_ClassicalRBF_SVM | Mirai | 0.1765 | 0.0100 | 0.0189 | 300 |
| PCA4_ClassicalRBF_SVM | Recon | 0.8462 | 0.0243 | 0.0472 | 453 |
| PCA4_ClassicalRBF_SVM | Spoofing | 0.5122 | 0.2100 | 0.2979 | 200 |
| PCA4_ClassicalRBF_SVM | Web | 0.4280 | 0.4942 | 0.4587 | 433 |
| PCA4_ClassicalRBF_SVM | BruteForce | 0.0984 | 0.3700 | 0.1555 | 100 |
| PCA4_ClassicalRBF_SVM | Malware | 0.1104 | 0.2045 | 0.1434 | 88 |
| PCA4_RandomForest | Benign | 0.3818 | 0.2100 | 0.2710 | 100 |
| PCA4_RandomForest | DDoS | 0.9688 | 0.9674 | 0.9681 | 2825 |
| PCA4_RandomForest | DoS | 0.9258 | 0.8463 | 0.8843 | 501 |
| PCA4_RandomForest | Mirai | 0.8916 | 0.9600 | 0.9246 | 300 |
| PCA4_RandomForest | Recon | 0.4600 | 0.5585 | 0.5045 | 453 |
| PCA4_RandomForest | Spoofing | 0.4088 | 0.3250 | 0.3621 | 200 |
| PCA4_RandomForest | Web | 0.4693 | 0.5289 | 0.4973 | 433 |
| PCA4_RandomForest | BruteForce | 0.1111 | 0.0800 | 0.0930 | 100 |
| PCA4_RandomForest | Malware | 0.2027 | 0.1705 | 0.1852 | 88 |
| PCA4_LightGBM | Benign | 0.1932 | 0.1700 | 0.1809 | 100 |
| PCA4_LightGBM | DDoS | 0.9724 | 0.9604 | 0.9663 | 2825 |
| PCA4_LightGBM | DoS | 0.9118 | 0.9082 | 0.9100 | 501 |
| PCA4_LightGBM | Mirai | 0.8468 | 0.9400 | 0.8910 | 300 |
| PCA4_LightGBM | Recon | 0.4211 | 0.5121 | 0.4622 | 453 |
| PCA4_LightGBM | Spoofing | 0.3699 | 0.2700 | 0.3121 | 200 |
| PCA4_LightGBM | Web | 0.4452 | 0.4503 | 0.4478 | 433 |
| PCA4_LightGBM | BruteForce | 0.0795 | 0.0700 | 0.0745 | 100 |
| PCA4_LightGBM | Malware | 0.1343 | 0.1023 | 0.1161 | 88 |
| PCA4_XGBoost | Benign | 0.3529 | 0.1800 | 0.2384 | 100 |
| PCA4_XGBoost | DDoS | 0.9659 | 0.9735 | 0.9697 | 2825 |
| PCA4_XGBoost | DoS | 0.9074 | 0.8802 | 0.8936 | 501 |
| PCA4_XGBoost | Mirai | 0.8787 | 0.8933 | 0.8860 | 300 |
| PCA4_XGBoost | Recon | 0.4872 | 0.5475 | 0.5156 | 453 |
| PCA4_XGBoost | Spoofing | 0.3826 | 0.2850 | 0.3266 | 200 |
| PCA4_XGBoost | Web | 0.4504 | 0.5450 | 0.4932 | 433 |
| PCA4_XGBoost | BruteForce | 0.0769 | 0.0400 | 0.0526 | 100 |
| PCA4_XGBoost | Malware | 0.1429 | 0.1250 | 0.1333 | 88 |
| QKSVM_Centralized_Clean | Benign | 0.2500 | 0.4000 | 0.3077 | 100 |
| QKSVM_Centralized_Clean | DDoS | 0.7609 | 0.9812 | 0.8571 | 2825 |
| QKSVM_Centralized_Clean | DoS | 0.2727 | 0.0120 | 0.0229 | 501 |
| QKSVM_Centralized_Clean | Mirai | 0.1667 | 0.0100 | 0.0189 | 300 |
| QKSVM_Centralized_Clean | Recon | 0.3478 | 0.0177 | 0.0336 | 453 |
| QKSVM_Centralized_Clean | Spoofing | 0.3662 | 0.1300 | 0.1919 | 200 |
| QKSVM_Centralized_Clean | Web | 0.3972 | 0.7136 | 0.5103 | 433 |
| QKSVM_Centralized_Clean | BruteForce | 0.0859 | 0.1400 | 0.1065 | 100 |
| QKSVM_Centralized_Clean | Malware | 0.0984 | 0.1364 | 0.1143 | 88 |

### Rare-class recall / F1 summary

Each cell is Recall / F1.

| Model | Benign (100) | Web (433) | BruteForce (100) | Malware (88) |
|---|---:|---:|---:|---:|
| LogisticRegression | 0.4400 / 0.3212 | 0.4365 / 0.3659 | 0.0200 / 0.0253 | 0.3864 / 0.1456 |
| ClassicalRBF_SVM | 0.4800 / 0.1313 | 0.0000 / 0.0000 | 0.5000 / 0.1344 | 0.0000 / 0.0000 |
| RandomForest | 0.2200 / 0.2973 | 0.7252 / 0.5847 | 0.0200 / 0.0299 | 0.0455 / 0.0842 |
| LightGBM | 0.5500 / 0.5759 | 0.6513 / 0.6058 | 0.4200 / 0.4693 | 0.3295 / 0.3537 |
| XGBoost | 0.3700 / 0.4379 | 0.6166 / 0.5705 | 0.2100 / 0.2781 | 0.4091 / 0.4364 |
| PCA4_LogisticRegression | 0.4900 / 0.3245 | 0.0000 / 0.0000 | 0.0900 / 0.0698 | 0.2045 / 0.1101 |
| PCA4_ClassicalRBF_SVM | 0.4000 / 0.3187 | 0.4942 / 0.4587 | 0.3700 / 0.1555 | 0.2045 / 0.1434 |
| PCA4_RandomForest | 0.2100 / 0.2710 | 0.5289 / 0.4973 | 0.0800 / 0.0930 | 0.1705 / 0.1852 |
| PCA4_LightGBM | 0.1700 / 0.1809 | 0.4503 / 0.4478 | 0.0700 / 0.0745 | 0.1023 / 0.1161 |
| PCA4_XGBoost | 0.1800 / 0.2384 | 0.5450 / 0.4932 | 0.0400 / 0.0526 | 0.1250 / 0.1333 |
| QKSVM_Centralized_Clean | 0.4000 / 0.3077 | 0.7136 / 0.5103 | 0.1400 / 0.1065 | 0.1364 / 0.1143 |

Low performance is not uniform across rare labels: the best-performing raw tree models recovered some rare labels better than the linear/RBF baselines, while BruteForce recall remained low for many models. Seed 123 QKSVM fixed-row recall was Benign 0.4000, Web 0.7136, BruteForce 0.1400, Malware 0.1364.

## 4. QKSVM versus PCA4 RBF-SVM

### Fixed primary E1 settings

| Model | C | Class weight | Accuracy | Balanced Accuracy | Macro-F1 |
|---|---:|---|---:|---:|---:|
| QKSVM_Centralized_Clean | 5 | balanced | 0.6380 | 0.2823 | 0.2404 |
| PCA4_ClassicalRBF_SVM | 5 | balanced | 0.1738 | 0.3014 | 0.1869 |

### Validation-selected comparison

The validation sweep selected C=50 with balanced class weights for both models. The validation scores below came from the validation sweep; the test scores are the single final evaluation after selection.

| Model | C | Class weight | Validation Macro-F1 | Validation Balanced Accuracy | Test Accuracy | Test Balanced Accuracy | Test Macro-F1 |
|---|---:|---|---:|---:|---:|---:|---:|
| QKSVM_IQP | 50 | balanced | 0.3176 | 0.3361 | 0.6474 | 0.3037 | 0.2845 |
| PCA4_RBF_SVM | 50 | balanced | 0.2980 | 0.3329 | 0.6496 | 0.2998 | 0.2756 |

On seed 123, the validation-selected QKSVM exceeded PCA4 RBF-SVM by 0.0089 test Macro-F1 (0.2845 vs 0.2756) and 0.0039 Balanced Accuracy (0.3037 vs 0.2998). At fixed C=5/balanced, the QKSVM primary row also had higher Macro-F1 (0.2404 vs 0.1869). This is a within-seed observation; it does not establish a general QKSVM advantage.

## 5. Seed 42 and seed 123 comparison

Both seeds used the same clean rare-class protocol and class support counts, but their row identities, fitted preprocessing and kernels differ. Table values are each seed’s fixed 11-model primary test comparison.

| Model | Seed-42 Macro-F1 | Seed-123 Macro-F1 | Difference | Seed-42 Balanced Acc. | Seed-123 Balanced Acc. |
|---|---:|---:|---:|---:|---:|
| LogisticRegression | 0.3648 | 0.3683 | +0.0035 | 0.3988 | 0.4081 |
| ClassicalRBF_SVM | 0.0606 | 0.0559 | -0.0047 | 0.2327 | 0.2200 |
| RandomForest | 0.5290 | 0.5463 | +0.0173 | 0.5292 | 0.5434 |
| LightGBM | 0.5968 | 0.6753 | +0.0785 | 0.5893 | 0.6662 |
| XGBoost | 0.5968 | 0.6455 | +0.0487 | 0.5889 | 0.6332 |
| PCA4_LogisticRegression | 0.1818 | 0.1900 | +0.0082 | 0.2463 | 0.2325 |
| PCA4_ClassicalRBF_SVM | 0.1404 | 0.1869 | +0.0465 | 0.2877 | 0.3014 |
| PCA4_RandomForest | 0.5380 | 0.5211 | -0.0169 | 0.5319 | 0.5163 |
| PCA4_LightGBM | 0.5297 | 0.4845 | -0.0452 | 0.5262 | 0.4870 |
| PCA4_XGBoost | 0.5287 | 0.5010 | -0.0276 | 0.5184 | 0.4966 |
| QKSVM_Centralized_Clean | 0.1255 | 0.2404 | +0.1149 | 0.2763 | 0.2823 |

Primary QKSVM Macro-F1 increased from 0.1255 (seed 42) to 0.2404 (seed 123), while PCA4 RBF-SVM increased from 0.1404 to 0.1869. Thus their fixed-setting ordering reverses across these two seeds. The raw boosted-tree scores also vary (LightGBM 0.5968 to 0.6753; XGBoost 0.5968 to 0.6455). Two seeds do not support statistical significance or broad superiority claims.

### Selected SVM comparison across seeds

| Model | Seed 42 selected C/weight | Seed 42 test Macro-F1 | Seed 123 selected C/weight | Seed 123 test Macro-F1 |
|---|---|---:|---|---:|
| QKSVM_IQP | 50/none | 0.2095 | 50/balanced | 0.2845 |
| PCA4_RBF_SVM | 50/none | 0.2239 | 50/balanced | 0.2756 |

Selected hyperparameter weighting differs by seed: seed 42 selected no class weights, while seed 123 selected balanced weights. The validation procedure was unchanged; this is a data-dependent selection outcome. Selected test ordering also reverses: seed 42 QKSVM 0.2095 vs PCA4 RBF-SVM 0.2239; seed 123 0.2845 vs 0.2756.

## 6. Kernel diagnostics

Seed-123 training Gram diagnostics from `kernels/kernel_diagnostics.json`:

| Diagnostic | Value |
|---|---:|
| Shape | 600 × 600 |
| Symmetry error | 0.0 |
| Diagonal range | 1.0–1.0 |
| Minimum eigenvalue | -6.186e-14 |
| PSD check | True (numerical tolerance) |
| Entropy effective rank | 2.2376 |
| Participation-ratio effective rank | 1.5530 |
| Top-10 eigenvalue share | 99.4381% |
| Centered one-hot KTA | 0.3795 |
| Train / validation / test kernel time | 3.04 / 8.02 / 35.94 s |

For comparison, seed-42 entropy effective rank was 2.2144 and participation ratio 1.5970; seed-123 values are 2.2376 and 1.5530. The spectra are similarly concentrated in these two samples. This descriptive comparison is not inferential.

## 7. Historical E1 reference

This report compares seed 123 with the clean seed-42 output, not with historical non-clean E1. The seed-42 output’s recorded hashes were checked before execution and remained unchanged. Historical samples are not used to infer a leakage effect.

## 8. Runtime and produced artifacts

- Whole runner wall time: **178.15 s**.
- Kernel time: train 3.04 s; validation 8.02 s; final test 35.94 s; sum 47.00 s.
- All 11 primary rows have `status=success`.
- New outputs: `run_manifest.json`; `E1/e1_raw_results.csv`; `E1/table_model_comparison.csv`; `E1/e1_per_class_metrics.csv`; `E1/validation_sweep.csv`; `E1/validation_selected_results.json`; `kernels/kernel_diagnostics.json` and recomputed kernel matrices; train-fitted preprocessor and encoded split cache inside this new run directory.

## 9. Limitations and interpretation

This is a two-seed, single-protocol clean rare-class check (seeds 42 and 123), not a multi-seed inferential study. The source has no persistent event identifier, so feature-content disjointness cannot prove event-level independence. BruteForce and Malware each have only 10 training examples; Malware test support is 88. Rare-class sampling does not represent the natural class prior. Model and class performance varies between the two samples, including a reversal in the QKSVM/PCA4 RBF-SVM ordering. The QKSVM kernel remains low-rank/concentrated, and these results do not demonstrate quantum advantage.

Suggested next step: review the two-seed results and decide whether to authorize seed 2026 for this same clean rare-class protocol. Do not generalize from the current two seeds. No further run was started.

## 10. Source files

- `E1_CLEAN_RARE_SEED123_RESULTS_REPORT.md` is generated from the files below.
- `results/clean_revalidation/e1_rare_seed123/run_manifest.json` (status, config/artifact/source hashes, supports, parameters, selection and runtime).
- `results/clean_revalidation/e1_rare_seed123/E1/e1_raw_results.csv` (11 primary metric rows and confusion matrices).
- `results/clean_revalidation/e1_rare_seed123/E1/e1_per_class_metrics.csv` (all nine class metrics for the 11 models).
- `results/clean_revalidation/e1_rare_seed123/E1/validation_sweep.csv` and `validation_selected_results.json` (validation selection and selected final test results).
- `results/clean_revalidation/e1_rare_seed123/kernels/kernel_diagnostics.json` and the run manifest (kernel diagnostics/timings).
- Seed-42 reference only: files under `results/clean_revalidation/e1_rare_seed42/`.
- Runner/tests modified minimally for seed-123 operation: `src/clean_e1_runner.py`; `tests/test_clean_e1_runner.py`.
