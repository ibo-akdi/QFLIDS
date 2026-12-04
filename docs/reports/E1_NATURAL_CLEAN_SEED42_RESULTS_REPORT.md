# E1 Natural Clean Seed 42 Results Report

**Status: COMPLETED.** The run executed only the Natural Clean E1 protocol for seed 42. No other seed/protocol or E2–E9 experiment was launched.

## 1. Run configuration and integrity

- Config: `configs/academic_natural_clean.yaml` (clean runner selected allowlisted Natural config `configs/academic_natural_clean.yaml`).
- Protocol/seed: `natural_prior`, 42; train/validation/test: 600 / 1,000 / 5,000 rows, each with 46 features.
- Output: `results/clean_revalidation/e1_natural_seed42/`.
- Run manifest status: `COMPLETED`; primary model count: 11/11.
- Source, clean artifact and sample SHA-256 fingerprints are recorded in `run_manifest.json`; pairwise train/validation/test content overlaps were all zero.
- Legacy cache use: `false`. Test evaluation was performed after validation selection was frozen. Scaler/PCA were fit on train only.
- Total runner runtime: **95.75 s** (~1.60 min). The run reported QKSVM kernel times: train 2.01 s, validation 5.55 s, final test 34.53 s.

### Class support

| Class | Train | Validation | Test |
| --- | --- | --- | --- |
| Benign | 14 | 23 | 118 |
| DDoS | 438 | 729 | 3637 |
| DoS | 104 | 173 | 868 |
| Mirai | 34 | 56 | 284 |
| Recon | 4 | 8 | 37 |
| Spoofing | 6 | 11 | 52 |
| Web | 0 | 0 | 3 |
| BruteForce | 0 | 0 | 1 |
| Malware | 0 | 0 | 0 |

Web and BruteForce had no train or validation examples; their test supports were 3 and 1. Malware had zero train, validation, and test support. Web/BruteForce test outcomes are not reliable class-generalization evidence, and Malware Recall/F1 is not estimable.

## 2. Model comparison on the common Natural test set

The primary Macro-F1 uses the fixed nine-class taxonomy with `zero_division=0`. Observed-class Macro-F1 is also shown as a diagnostic over classes present in `y_true` or `y_pred`. Balanced Accuracy averages Recall over classes with positive true support in this test split (eight classes).

| Model | Accuracy | Balanced Accuracy | Fixed 9-class Macro-F1 | Observed-class Macro-F1 | Weighted-F1 | Train (s) | Inference/test prediction (s) | Total model time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | 0.7432 | 0.4021 | 0.3563 | 0.4008 | 0.7508 | 2.11 | 0.01 | 2.11 |
| ClassicalRBF_SVM | 0.0660 | 0.2473 | 0.0785 | 0.0883 | 0.0129 | 0.36 | 1.32 | 1.68 |
| RandomForest | 0.9766 | 0.5152 | 0.4529 | 0.5095 | 0.9720 | 0.37 | 0.14 | 0.51 |
| LightGBM | 0.9810 | 0.5630 | 0.5036 | 0.5665 | 0.9797 | 7.56 | 0.17 | 7.73 |
| XGBoost | 0.9788 | 0.5336 | 0.4753 | 0.5347 | 0.9774 | 6.40 | 0.03 | 6.43 |
| PCA4_LogisticRegression | 0.7122 | 0.2251 | 0.1847 | 0.2078 | 0.6291 | 0.04 | 0.01 | 0.05 |
| PCA4_ClassicalRBF_SVM | 0.7176 | 0.2365 | 0.1731 | 0.1948 | 0.6319 | 0.27 | 1.02 | 1.29 |
| PCA4_RandomForest | 0.8428 | 0.3908 | 0.3515 | 0.3955 | 0.8329 | 0.36 | 0.13 | 0.48 |
| PCA4_LightGBM | 0.8376 | 0.4155 | 0.3667 | 0.4126 | 0.8364 | 12.10 | 0.29 | 12.39 |
| PCA4_XGBoost | 0.8394 | 0.4024 | 0.3562 | 0.4007 | 0.8344 | 6.30 | 0.03 | 6.33 |
| QKSVM_Centralized_Clean | 0.7148 | 0.2020 | 0.1550 | 0.1744 | 0.6254 | 0.12 | 0.12 | 36.78 |

The highest primary Macro-F1 among the 11 fixed-model rows was LightGBM (0.5036); it also had the highest Balanced Accuracy (0.5630). This is a result for this single Natural seed-42 sample only.

## 3. Full per-class precision, recall, F1 and support

The following values are read from `E1/e1_per_class_metrics.csv`. For a class with zero test support and no predictions, precision/recall/F1 are `NR` (not estimable); for test-supported Web/BruteForce classes, zero Recall/F1 indicates the models did not detect those few examples.

| Model | Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- | --- |
| LogisticRegression | Benign | 0.6667 | 0.6441 | 0.6552 | 118 |
| LogisticRegression | DDoS | 0.8582 | 0.8122 | 0.8346 | 3637 |
| LogisticRegression | DoS | 0.3659 | 0.4482 | 0.4029 | 868 |
| LogisticRegression | Mirai | 0.9559 | 0.9930 | 0.9741 | 284 |
| LogisticRegression | Recon | 0.3636 | 0.1081 | 0.1667 | 37 |
| LogisticRegression | Spoofing | 0.1467 | 0.2115 | 0.1732 | 52 |
| LogisticRegression | Web | 0.0000 | 0.0000 | 0.0000 | 3 |
| LogisticRegression | BruteForce | 0.0000 | 0.0000 | 0.0000 | 1 |
| LogisticRegression | Malware | NR | NR | NR | 0 |
| ClassicalRBF_SVM | Benign | 0.0000 | 0.0000 | 0.0000 | 118 |
| ClassicalRBF_SVM | DDoS | 0.0000 | 0.0000 | 0.0000 | 3637 |
| ClassicalRBF_SVM | DoS | 0.6000 | 0.0035 | 0.0069 | 868 |
| ClassicalRBF_SVM | Mirai | 0.0591 | 0.9965 | 0.1116 | 284 |
| ClassicalRBF_SVM | Recon | 0.1619 | 0.4595 | 0.2394 | 37 |
| ClassicalRBF_SVM | Spoofing | 0.2621 | 0.5192 | 0.3484 | 52 |
| ClassicalRBF_SVM | Web | 0.0000 | 0.0000 | 0.0000 | 3 |
| ClassicalRBF_SVM | BruteForce | 0.0000 | 0.0000 | 0.0000 | 1 |
| ClassicalRBF_SVM | Malware | NR | NR | NR | 0 |
| RandomForest | Benign | 0.6433 | 0.9322 | 0.7612 | 118 |
| RandomForest | DDoS | 0.9921 | 0.9981 | 0.9951 | 3637 |
| RandomForest | DoS | 0.9884 | 0.9793 | 0.9838 | 868 |
| RandomForest | Mirai | 0.9861 | 0.9965 | 0.9912 | 284 |
| RandomForest | Recon | 1.0000 | 0.0811 | 0.1500 | 37 |
| RandomForest | Spoofing | 0.3500 | 0.1346 | 0.1944 | 52 |
| RandomForest | Web | 0.0000 | 0.0000 | 0.0000 | 3 |
| RandomForest | BruteForce | 0.0000 | 0.0000 | 0.0000 | 1 |
| RandomForest | Malware | NR | NR | NR | 0 |
| LightGBM | Benign | 0.6800 | 0.8644 | 0.7612 | 118 |
| LightGBM | DDoS | 0.9986 | 0.9978 | 0.9982 | 3637 |
| LightGBM | DoS | 0.9977 | 0.9965 | 0.9971 | 868 |
| LightGBM | Mirai | 0.9688 | 0.9824 | 0.9755 | 284 |
| LightGBM | Recon | 0.6111 | 0.2973 | 0.4000 | 37 |
| LightGBM | Spoofing | 0.4419 | 0.3654 | 0.4000 | 52 |
| LightGBM | Web | 0.0000 | 0.0000 | 0.0000 | 3 |
| LightGBM | BruteForce | 0.0000 | 0.0000 | 0.0000 | 1 |
| LightGBM | Malware | NR | NR | NR | 0 |
| XGBoost | Benign | 0.6978 | 0.8220 | 0.7549 | 118 |
| XGBoost | DDoS | 0.9962 | 0.9997 | 0.9979 | 3637 |
| XGBoost | DoS | 1.0000 | 0.9965 | 0.9983 | 868 |
| XGBoost | Mirai | 0.9892 | 0.9648 | 0.9768 | 284 |
| XGBoost | Recon | 0.3200 | 0.2162 | 0.2581 | 37 |
| XGBoost | Spoofing | 0.3182 | 0.2692 | 0.2917 | 52 |
| XGBoost | Web | 0.0000 | 0.0000 | 0.0000 | 3 |
| XGBoost | BruteForce | 0.0000 | 0.0000 | 0.0000 | 1 |
| XGBoost | Malware | NR | NR | NR | 0 |
| PCA4_LogisticRegression | Benign | 0.6759 | 0.6186 | 0.6460 | 118 |
| PCA4_LogisticRegression | DDoS | 0.7483 | 0.9541 | 0.8388 | 3637 |
| PCA4_LogisticRegression | DoS | 0.0000 | 0.0000 | 0.0000 | 868 |
| PCA4_LogisticRegression | Mirai | 0.1026 | 0.0282 | 0.0442 | 284 |
| PCA4_LogisticRegression | Recon | 1.0000 | 0.0270 | 0.0526 | 37 |
| PCA4_LogisticRegression | Spoofing | 0.0526 | 0.1731 | 0.0807 | 52 |
| PCA4_LogisticRegression | Web | 0.0000 | 0.0000 | 0.0000 | 3 |
| PCA4_LogisticRegression | BruteForce | 0.0000 | 0.0000 | 0.0000 | 1 |
| PCA4_LogisticRegression | Malware | NR | NR | NR | 0 |
| PCA4_ClassicalRBF_SVM | Benign | 0.3133 | 0.6186 | 0.4160 | 118 |
| PCA4_ClassicalRBF_SVM | DDoS | 0.7526 | 0.9577 | 0.8428 | 3637 |
| PCA4_ClassicalRBF_SVM | DoS | 0.3333 | 0.0196 | 0.0370 | 868 |
| PCA4_ClassicalRBF_SVM | Mirai | 0.0000 | 0.0000 | 0.0000 | 284 |
| PCA4_ClassicalRBF_SVM | Recon | 0.1429 | 0.0270 | 0.0455 | 37 |
| PCA4_ClassicalRBF_SVM | Spoofing | 0.1818 | 0.2692 | 0.2171 | 52 |
| PCA4_ClassicalRBF_SVM | Web | 0.0000 | 0.0000 | 0.0000 | 3 |
| PCA4_ClassicalRBF_SVM | BruteForce | 0.0000 | 0.0000 | 0.0000 | 1 |
| PCA4_ClassicalRBF_SVM | Malware | NR | NR | NR | 0 |
| PCA4_RandomForest | Benign | 0.6276 | 0.7712 | 0.6920 | 118 |
| PCA4_RandomForest | DDoS | 0.8834 | 0.9434 | 0.9124 | 3637 |
| PCA4_RandomForest | DoS | 0.6892 | 0.5518 | 0.6129 | 868 |
| PCA4_RandomForest | Mirai | 0.8655 | 0.7254 | 0.7893 | 284 |
| PCA4_RandomForest | Recon | 0.0000 | 0.0000 | 0.0000 | 37 |
| PCA4_RandomForest | Spoofing | 0.1892 | 0.1346 | 0.1573 | 52 |
| PCA4_RandomForest | Web | 0.0000 | 0.0000 | 0.0000 | 3 |
| PCA4_RandomForest | BruteForce | 0.0000 | 0.0000 | 0.0000 | 1 |
| PCA4_RandomForest | Malware | NR | NR | NR | 0 |
| PCA4_LightGBM | Benign | 0.6316 | 0.7119 | 0.6693 | 118 |
| PCA4_LightGBM | DDoS | 0.9092 | 0.9112 | 0.9102 | 3637 |
| PCA4_LightGBM | DoS | 0.6267 | 0.6440 | 0.6352 | 868 |
| PCA4_LightGBM | Mirai | 0.8405 | 0.7606 | 0.7985 | 284 |
| PCA4_LightGBM | Recon | 0.0909 | 0.0270 | 0.0417 | 37 |
| PCA4_LightGBM | Spoofing | 0.2258 | 0.2692 | 0.2456 | 52 |
| PCA4_LightGBM | Web | 0.0000 | 0.0000 | 0.0000 | 3 |
| PCA4_LightGBM | BruteForce | 0.0000 | 0.0000 | 0.0000 | 1 |
| PCA4_LightGBM | Malware | NR | NR | NR | 0 |
| PCA4_XGBoost | Benign | 0.6000 | 0.6864 | 0.6403 | 118 |
| PCA4_XGBoost | DDoS | 0.8978 | 0.9255 | 0.9115 | 3637 |
| PCA4_XGBoost | DoS | 0.6474 | 0.5945 | 0.6198 | 868 |
| PCA4_XGBoost | Mirai | 0.8571 | 0.7817 | 0.8177 | 284 |
| PCA4_XGBoost | Recon | 0.0000 | 0.0000 | 0.0000 | 37 |
| PCA4_XGBoost | Spoofing | 0.2034 | 0.2308 | 0.2162 | 52 |
| PCA4_XGBoost | Web | 0.0000 | 0.0000 | 0.0000 | 3 |
| PCA4_XGBoost | BruteForce | 0.0000 | 0.0000 | 0.0000 | 1 |
| PCA4_XGBoost | Malware | NR | NR | NR | 0 |
| QKSVM_Centralized_Clean | Benign | 0.2698 | 0.4915 | 0.3483 | 118 |
| QKSVM_Centralized_Clean | DDoS | 0.7462 | 0.9618 | 0.8404 | 3637 |
| QKSVM_Centralized_Clean | DoS | 0.3548 | 0.0127 | 0.0245 | 868 |
| QKSVM_Centralized_Clean | Mirai | 0.0000 | 0.0000 | 0.0000 | 284 |
| QKSVM_Centralized_Clean | Recon | 0.2000 | 0.0541 | 0.0851 | 37 |
| QKSVM_Centralized_Clean | Spoofing | 0.0980 | 0.0962 | 0.0971 | 52 |
| QKSVM_Centralized_Clean | Web | 0.0000 | 0.0000 | 0.0000 | 3 |
| QKSVM_Centralized_Clean | BruteForce | 0.0000 | 0.0000 | 0.0000 | 1 |
| QKSVM_Centralized_Clean | Malware | NR | NR | NR | 0 |

Notable results: raw LightGBM recalls were Benign 0.8644, DDoS 0.9978, DoS 0.9965, Mirai 0.9824, Recon 0.2973, and Spoofing 0.3654. Across all models, Web and BruteForce recall were 0 on supports 3 and 1; Malware had no test support.

### Confusion matrices

All 11 fixed-model confusion matrices are preserved in the `confusion_matrix` column of `E1/e1_raw_results.csv`; the two QKSVM/PCA4 RBF-SVM fixed and validation-selected matrices are also in `E1/validation_selected_results.json`. They use the fixed nine-class label order from the run manifest. The model CSV and JSON files are the authoritative machine-readable record.

## 4. Fixed and validation-selected kernel SVM results

The validation search used C in [0.1, 1, 5, 10, 50] and class weight in {balanced, none}; selection was fixed-nine validation Macro-F1, then validation Balanced Accuracy, then smaller C. The test labels were not used for this choice.

| Model | Setting | C | class_weight | Accuracy | Balanced Accuracy | Fixed 9-class Macro-F1 | Observed-class Macro-F1 | Weighted-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| QKSVM_IQP | fixed_E1_C5_balanced | 5.0000 | balanced | 0.7148 | 0.2020 | 0.1550 | 0.1744 | 0.6254 |
| QKSVM_IQP | validation_selected | 50.0000 | none | 0.7404 | 0.2148 | 0.1789 | 0.2012 | 0.6413 |
| PCA4_RBF_SVM | fixed_E1_C5_balanced | 5.0000 | balanced | 0.7176 | 0.2365 | 0.1731 | 0.1948 | 0.6319 |
| PCA4_RBF_SVM | validation_selected | 1.0000 | none | 0.7434 | 0.2273 | 0.1771 | 0.1992 | 0.6389 |

- Validation selected QKSVM: C=50, no class weighting; validation fixed-nine Macro-F1 0.1822 (observed-class 0.2733). Its final test fixed-nine Macro-F1 was 0.1789 versus 0.1550 for fixed E1 C=5/balanced.
- Validation selected PCA4 RBF-SVM: C=1, no class weighting; validation fixed-nine Macro-F1 0.1838 (observed-class 0.2757). Its final test fixed-nine Macro-F1 was 0.1771 versus 0.1731 for fixed E1 C=5/balanced.
- On this seed, validation-selected QKSVM exceeded validation-selected PCA4 RBF-SVM by 0.0018 fixed-nine test Macro-F1, while its Balanced Accuracy was 0.2148 versus 0.2273. This small single-seed difference is not evidence of a general advantage. Raw LightGBM and other tree baselines were substantially stronger on the primary metrics.

## 5. QKSVM and kernel diagnostics

Fixed QKSVM C=5/balanced achieved Accuracy 0.7148, Balanced Accuracy 0.2020, fixed-nine Macro-F1 0.1550, observed-class Macro-F1 0.1744 and Weighted-F1 0.6254. It did not outperform the fixed PCA4 RBF-SVM on fixed-nine Macro-F1 (0.1731), and it was below the strongest classical baseline, LightGBM (0.5036). Validation-selected QKSVM (0.1789) was nearly tied with validation-selected PCA4 RBF-SVM (0.1771); the observed difference is descriptive only.

The train Gram matrix was symmetric with unit diagonal and no materially negative eigenvalues (minimum eigenvalue about −1.36×10⁻¹³, numerical round-off); the validator marked it PSD. Effective-rank diagnostics were low: entropy effective rank 1.158 and participation-ratio rank 1.047. The top ten eigenvalues accounted for 99.995% of the positive spectrum; centered one-hot kernel alignment was 0.0660. These diagnostics describe this fitted training kernel and do not alone establish a causal explanation for model performance.

## 6. Rare-Class comparison (separate protocol; reference only)

The Rare-Class clean runs used separate quota-based samples. They are shown only as protocol-distinct reference values and must not be interpreted as a controlled estimate of “cleaning” effects or directly ranked against Natural.

| Model (fixed primary row) | Rare seed 42 Macro-F1 / BA | Rare seed 123 Macro-F1 / BA | Rare seed 2026 Macro-F1 / BA | Natural seed 42 Macro-F1 / BA |
| --- | --- | --- | --- | --- |
| QKSVM_Centralized_Clean | 0.1255 / 0.2763 | 0.2404 / 0.2823 | 0.2312 / 0.2697 | 0.1550 / 0.2020 |
| PCA4_ClassicalRBF_SVM | 0.1404 / 0.2877 | 0.1869 / 0.3014 | 0.1331 / 0.2464 | 0.1731 / 0.2365 |
| LightGBM | 0.5968 / 0.5893 | 0.6753 / 0.6662 | 0.6858 / 0.6691 | 0.5036 / 0.5630 |
| XGBoost | 0.5968 / 0.5889 | 0.6455 / 0.6332 | 0.6759 / 0.6605 | 0.4753 / 0.5336 |
| RandomForest | 0.5290 / 0.5292 | 0.5463 / 0.5434 | 0.5649 / 0.5545 | 0.4529 / 0.5152 |

Rare-Class sample manifests and result CSVs are in `results/clean_revalidation/e1_rare_seed{42,123,2026}/`. The rare-class outputs predate the new observed-class diagnostic field; since their test supports cover all nine classes, their recorded Macro-F1 corresponds to the nine-class test taxonomy. Differences between Natural and Rare-Class reflect distinct sampling protocols and supports as well as model behavior; they cannot be attributed solely to data integrity or model quality.

For the fixed QKSVM row, Rare-Class Macro-F1 was 0.1255, 0.2404, and 0.2312 across seeds 42/123/2026, compared with Natural seed-42 0.1550. Fixed PCA4 RBF-SVM was 0.1404, 0.1869, and 0.1331 in the Rare-Class runs and 0.1731 in Natural. These descriptive cross-protocol values are not a paired comparison.

## 7. PCA4 effect in Natural seed 42

Fixed-nine Macro-F1 change (PCA4 minus raw, same sample and fixed baseline settings):

| Raw model | PCA4 model | Raw Macro-F1 | PCA4 Macro-F1 | Delta | Raw BA | PCA4 BA |
| --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | PCA4_LogisticRegression | 0.3563 | 0.1847 | -0.1716 | 0.4021 | 0.2251 |
| ClassicalRBF_SVM | PCA4_ClassicalRBF_SVM | 0.0785 | 0.1731 | 0.0947 | 0.2473 | 0.2365 |
| RandomForest | PCA4_RandomForest | 0.4529 | 0.3515 | -0.1013 | 0.5152 | 0.3908 |
| LightGBM | PCA4_LightGBM | 0.5036 | 0.3667 | -0.1368 | 0.5630 | 0.4155 |
| XGBoost | PCA4_XGBoost | 0.4753 | 0.3562 | -0.1191 | 0.5336 | 0.4024 |

PCA4 reduced Macro-F1 for four of five raw classical counterparts in this run; the raw RBF-SVM is an exception because its fixed model collapsed heavily toward minority classes and had very low accuracy. PCA4 did not make the RBF-SVM a strong model overall. This is descriptive, with no tuning for the fixed classical baselines.

## 8. Scientific interpretation and limitations

- The natural-prior sample leaves Web, BruteForce and Malware absent from train and validation. Models cannot learn those categories; the two nonzero test supports are too small for robust class-level claims, and Malware test performance is not estimable.
- Fixed-nine Macro-F1 includes unsupported classes as zero by the declared `zero_division=0` convention. Observed-class Macro-F1 is separately reported; Balanced Accuracy is over the eight test-supported classes. These metrics have different denominators.
- Results represent one sampled seed from the same source dataset, not independent datasets. No statistical significance or broad model superiority is claimed.
- The kernel is numerically well-behaved in the recorded diagnostics, but low effective rank and low alignment are descriptive properties; no quantum advantage is demonstrated.
- The Natural and Rare-Class experiments are distinct protocols. Their metrics are not interchangeable and cross-protocol differences are not causal evidence.
- No source data or clean artifacts were modified. No subsequent Natural seeds, Rare-Class reruns, E2–E9 experiments, or manuscript edits were performed.

## 9. Result files

- `results/clean_revalidation/e1_natural_seed42/run_manifest.json` — status, fingerprints, parameters, selected settings, supports, runtime.
- `results/clean_revalidation/e1_natural_seed42/E1/e1_raw_results.csv` — 11 model rows, headline metrics, timings and confusion matrices.
- `results/clean_revalidation/e1_natural_seed42/E1/e1_per_class_metrics.csv` — all model/class precision, recall, F1 and support.
- `results/clean_revalidation/e1_natural_seed42/E1/validation_sweep.csv` — validation-only parameter sweep.
- `results/clean_revalidation/e1_natural_seed42/E1/validation_selected_results.json` — fixed and validation-selected QKSVM/PCA4 RBF-SVM test metrics and confusion matrices.
- `results/clean_revalidation/e1_natural_seed42/kernels/kernel_diagnostics.json` — kernel numerical, spectral and timing diagnostics.

**Outcome: COMPLETED (11/11 models).** The run completed successfully in 95.75 seconds. No training failure occurred; the only console noise was a non-fatal joblib CPU-core detection diagnostic on Windows. The run manifest is the authoritative completion record.

## Appendix A. Confusion matrices

Rows are true classes and columns are predicted classes. Order: Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware. Each matrix uses the common 5,000-row Natural test set.

### LogisticRegression

```text
[[76,9,2,3,2,26,0,0,0],[7,2954,667,0,0,9,0,0,0],[4,465,389,0,1,9,0,0,0],[0,0,0,282,0,2,0,0,0],[7,5,5,0,4,16,0,0,0],[20,8,0,9,4,11,0,0,0],[0,0,0,1,0,2,0,0,0],[0,1,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0]]
```

### ClassicalRBF_SVM

```text
[[0,0,0,0,61,57,0,0,0],[0,0,1,3635,0,1,0,0,0],[0,0,3,865,0,0,0,0,0],[0,0,1,283,0,0,0,0,0],[0,0,0,4,17,16,0,0,0],[0,0,0,0,25,27,0,0,0],[0,0,0,0,1,2,0,0,0],[0,0,0,0,1,0,0,0,0],[0,0,0,0,0,0,0,0,0]]
```

### RandomForest

```text
[[110,0,3,0,0,5,0,0,0],[4,3630,3,0,0,0,0,0,0],[0,18,850,0,0,0,0,0,0],[1,0,0,283,0,0,0,0,0],[20,4,2,0,3,8,0,0,0],[33,6,2,4,0,7,0,0,0],[3,0,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0]]
```

### LightGBM

```text
[[102,0,0,1,2,13,0,0,0],[4,3629,1,1,1,1,0,0,0],[0,3,865,0,0,0,0,0,0],[2,1,1,279,0,1,0,0,0],[17,1,0,0,11,8,0,0,0],[22,0,0,7,4,19,0,0,0],[3,0,0,0,0,0,0,0,0],[0,0,0,0,0,1,0,0,0],[0,0,0,0,0,0,0,0,0]]
```

### XGBoost

```text
[[97,1,0,0,3,17,0,0,0],[1,3636,0,0,0,0,0,0,0],[0,3,865,0,0,0,0,0,0],[3,1,0,274,4,2,0,0,0],[12,8,0,0,8,9,0,0,0],[24,1,0,3,10,14,0,0,0],[2,0,0,0,0,1,0,0,0],[0,0,0,0,0,1,0,0,0],[0,0,0,0,0,0,0,0,0]]
```

### PCA4_LogisticRegression

```text
[[73,7,1,1,0,36,0,0,0],[3,3470,1,50,0,113,0,0,0],[0,842,0,19,0,7,0,0,0],[0,276,0,8,0,0,0,0,0],[6,23,2,0,1,5,0,0,0],[25,17,1,0,0,9,0,0,0],[1,2,0,0,0,0,0,0,0],[0,0,0,0,0,1,0,0,0],[0,0,0,0,0,0,0,0,0]]
```

### PCA4_ClassicalRBF_SVM

```text
[[73,7,1,0,6,31,0,0,0],[113,3483,27,4,0,10,0,0,0],[6,839,17,0,0,6,0,0,0],[0,274,6,0,0,4,0,0,0],[9,16,0,0,1,11,0,0,0],[30,8,0,0,0,14,0,0,0],[1,1,0,0,0,1,0,0,0],[1,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0]]
```

### PCA4_RandomForest

```text
[[91,9,1,1,0,16,0,0,0],[5,3431,185,14,0,2,0,0,0],[0,373,479,13,0,3,0,0,0],[0,49,27,206,0,2,0,0,0],[16,13,1,1,0,6,0,0,0],[32,7,2,3,1,7,0,0,0],[1,1,0,0,0,1,0,0,0],[0,1,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0]]
```

### PCA4_LightGBM

```text
[[84,3,3,0,3,25,0,0,0],[11,3314,285,18,1,8,0,0,0],[0,289,559,17,0,3,0,0,0],[0,27,39,216,0,2,0,0,0],[13,9,4,1,1,9,0,0,0],[22,3,2,5,6,14,0,0,0],[2,0,0,0,0,1,0,0,0],[1,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0]]
```

### PCA4_XGBoost

```text
[[81,4,1,4,0,28,0,0,0],[6,3366,245,14,0,6,0,0,0],[1,336,516,12,0,3,0,0,0],[3,28,30,222,0,1,0,0,0],[14,11,2,1,0,9,0,0,0],[28,3,3,5,1,12,0,0,0],[2,0,0,1,0,0,0,0,0],[0,1,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0]]
```

### QKSVM_Centralized_Clean

```text
[[58,17,0,0,4,39,0,0,0],[115,3498,15,5,1,3,0,0,0],[6,849,11,0,1,1,0,0,0],[0,279,5,0,0,0,0,0,0],[7,25,0,0,2,3,0,0,0],[27,18,0,0,2,5,0,0,0],[1,2,0,0,0,0,0,0,0],[1,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0]]
```

### QKSVM_Centralized_Clean_validation_selected (validation-selected)

```text
[[73,14,1,0,0,30,0,0,0],[5,3616,10,5,0,1,0,0,0],[0,859,8,0,0,1,0,0,0],[0,279,5,0,0,0,0,0,0],[8,27,0,0,0,2,0,0,0],[27,20,0,0,0,5,0,0,0],[1,2,0,0,0,0,0,0,0],[1,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0]]
```

### PCA4_ClassicalRBF_SVM_validation_selected (validation-selected)

```text
[[97,21,0,0,0,0,0,0,0],[7,3619,9,2,0,0,0,0,0],[0,867,1,0,0,0,0,0,0],[0,281,3,0,0,0,0,0,0],[9,28,0,0,0,0,0,0,0],[31,21,0,0,0,0,0,0,0],[1,2,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0]]
```
