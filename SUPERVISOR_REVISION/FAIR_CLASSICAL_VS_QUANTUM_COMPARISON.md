# Fair classical versus quantum model comparison

## Protocol

All five seeds use 600 training samples, fixed 1000 validation and 5000 test samples, 46 raw source features and train-only PCA4 for the primary matched comparison. Classical RBF-SVM tunes C∈{0.1,1,5,10} and gamma∈{scale,0.25,1} on validation Macro-F1 (tie: smaller C). Quantum Nyström-SVC tunes C over the same C set on validation Macro-F1 (tie: smaller C), with 16 synthetic landmarks; exact full quantum-kernel SVC uses the same C grid and is run only at n≤1200. LightGBM PCA4 and raw46 are fixed-config controls (180 estimators, learning_rate=.05, num_leaves=15, balanced class weights), not validation-tuned. PCA is fit only on train. All test metrics are computed after selection/final fit.

## Five-seed 600-row results

| Seed | Classical RBF-SVM PCA4 | Quantum Nyström-SVC PCA4 | Exact quantum SVC PCA4 | LightGBM PCA4 | LightGBM raw46 |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.1511 / 0.3043 | 0.1461 / 0.2671 | 0.1520 / 0.2720 | 0.5324 / 0.5274 | 0.6029 / 0.5936 |
| 123 | 0.2730 / 0.3032 | 0.1670 / 0.2866 | 0.2482 / 0.2865 | 0.4849 / 0.4874 | 0.6872 / 0.6799 |
| 2026 | 0.2167 / 0.2603 | 0.2285 / 0.2757 | 0.2312 / 0.2697 | 0.5045 / 0.5067 | 0.6908 / 0.6739 |
| 31415 | 0.1675 / 0.2910 | 0.1467 / 0.2667 | 0.1574 / 0.2775 | 0.5153 / 0.5155 | 0.6800 / 0.6682 |
| 27182 | 0.2149 / 0.3359 | 0.1604 / 0.3260 | 0.2077 / 0.3402 | 0.5064 / 0.5019 | 0.6803 / 0.6694 |

Each cell is Macro-F1 / Balanced Accuracy. The first two columns are the main matched comparison on four PCA features; exact quantum SVC is a separate full-kernel estimator. LightGBM raw46 is an intentionally different feature-budget reference. Hyperparameter selection is validation-only for both SVMs. LightGBM values are fixed-configuration controls and should not be read as tuned optima.

Across the five seeds, each data split is derived from the same CICIoT2023 source pool and is not an independent external dataset. New seeds 31415 and 27182 have their own source-clean validation/test samples; results are descriptive. Per-class metrics, confusion matrices, selected parameters and run costs are in `results/supervisor_revision/sample_size_study/runs_attempt02/results.json`.


## Read-only E1 fixed-setting references (context, not substituted)

The existing E1 PCA4 RBF-SVM and PCA4 LightGBM outputs were inspected before interpreting this new validation-tuned comparison. The E1 table reports fixed historical settings and therefore is not numerically interchangeable with the present validation-tuned SVM grid or the fixed 180-tree LightGBM control. E1 files were not changed.

| Seed | Existing E1 method | Macro-F1 | Balanced Accuracy | Accuracy | Weighted-F1 |
|---:|---|---:|---:|---:|---:|
| 42 | PCA4_ClassicalRBF_SVM | 0.1404 | 0.2877 | 0.1402 | 0.0602 |
| 42 | PCA4_LightGBM | 0.5297 | 0.5262 | 0.8156 | 0.8120 |
| 123 | PCA4_ClassicalRBF_SVM | 0.1869 | 0.3014 | 0.1738 | 0.0946 |
| 123 | PCA4_LightGBM | 0.4845 | 0.4870 | 0.7928 | 0.7909 |
| 2026 | PCA4_ClassicalRBF_SVM | 0.1331 | 0.2464 | 0.1166 | 0.0693 |
| 2026 | PCA4_LightGBM | 0.5048 | 0.5066 | 0.7968 | 0.7947 |

The present five-seed study is an additional, explicitly versioned validation-controlled comparison. Differences from E1 reflect model-selection and fixed-model configuration differences, not corrected or replaced E1 scores.
