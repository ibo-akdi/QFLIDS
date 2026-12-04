# 20-seed central model and learning-curve report

## Scope and validation

The 20-seed × four-size matrix contains 80 validated seed-size cells at 600, 1,200, 2,400, and 4,800 rows, with five model families where in-scope. Fourteen cells were reused from the prior attempt02 result artifact only after the current NPZ fingerprint matched; 66 cells were newly executed in this extension. A seed7/600 pilot appears in both batch manifest lists due bookkeeping, but represents one run, not two. All test confusion matrices were independently checked against Fixed-9 Macro-F1, balanced accuracy, and accuracy. Source data and holdouts are the same CICIoT2023 pool; seeds are sample/RNG replicates, not independent datasets. Per-seed/model raw summary is provided in `central_per_seed_results.csv`.

## Fixed-9 Macro-F1 by training size

| Training rows | Model | n | Mean ± sample SD | Median | Min–max | 95% t CI |
|---:|---|---:|---:|---:|---:|---|
| 600 | classical_rbf_svm_pca4 | 20 | 0.2078 ± 0.0455 | 0.1993 | 0.1511–0.3481 | [0.1865, 0.2291] |
| 600 | quantum_nystrom_svc_pca4 | 20 | 0.1860 ± 0.0351 | 0.1778 | 0.1329–0.2450 | [0.1695, 0.2024] |
| 600 | quantum_exact_svc_pca4 | 20 | 0.1943 ± 0.0295 | 0.1934 | 0.1520–0.2482 | [0.1805, 0.2081] |
| 600 | lightgbm_pca4 | 20 | 0.4994 ± 0.0224 | 0.5030 | 0.4648–0.5399 | [0.4889, 0.5099] |
| 600 | lightgbm_raw46 | 20 | 0.6689 ± 0.0270 | 0.6792 | 0.6029–0.7049 | [0.6562, 0.6815] |
| 1200 | classical_rbf_svm_pca4 | 20 | 0.1699 ± 0.0320 | 0.1688 | 0.1052–0.2335 | [0.1549, 0.1848] |
| 1200 | quantum_nystrom_svc_pca4 | 20 | 0.1385 ± 0.0375 | 0.1332 | 0.0818–0.2242 | [0.1209, 0.1560] |
| 1200 | quantum_exact_svc_pca4 | 20 | 0.1569 ± 0.0401 | 0.1493 | 0.1013–0.2295 | [0.1381, 0.1757] |
| 1200 | lightgbm_pca4 | 20 | 0.4201 ± 0.0163 | 0.4146 | 0.3985–0.4496 | [0.4125, 0.4277] |
| 1200 | lightgbm_raw46 | 20 | 0.6770 ± 0.0256 | 0.6687 | 0.6390–0.7297 | [0.6650, 0.6890] |
| 2400 | classical_rbf_svm_pca4 | 20 | 0.1968 ± 0.0432 | 0.1958 | 0.1041–0.2614 | [0.1765, 0.2170] |
| 2400 | quantum_nystrom_svc_pca4 | 20 | 0.1668 ± 0.0444 | 0.1574 | 0.0912–0.2341 | [0.1460, 0.1876] |
| 2400 | quantum_exact_svc_pca4 | 0 | NOT RUN | — | — | — |
| 2400 | lightgbm_pca4 | 20 | 0.4203 ± 0.0168 | 0.4193 | 0.3835–0.4581 | [0.4124, 0.4281] |
| 2400 | lightgbm_raw46 | 20 | 0.6456 ± 0.0185 | 0.6412 | 0.6199–0.6793 | [0.6369, 0.6542] |
| 4800 | classical_rbf_svm_pca4 | 20 | 0.2219 ± 0.0371 | 0.2191 | 0.1440–0.2886 | [0.2046, 0.2393] |
| 4800 | quantum_nystrom_svc_pca4 | 20 | 0.1990 ± 0.0283 | 0.2025 | 0.1377–0.2356 | [0.1858, 0.2123] |
| 4800 | quantum_exact_svc_pca4 | 0 | NOT RUN | — | — | — |
| 4800 | lightgbm_pca4 | 20 | 0.4176 ± 0.0135 | 0.4189 | 0.3990–0.4427 | [0.4112, 0.4239] |
| 4800 | lightgbm_raw46 | 20 | 0.6304 ± 0.0187 | 0.6245 | 0.6036–0.6660 | [0.6217, 0.6392] |

## Balanced Accuracy by training size

| Training rows | Model | n | Mean ± sample SD | Median | Min–max | 95% t CI |
|---:|---|---:|---:|---:|---:|---|
| 600 | classical_rbf_svm_pca4 | 20 | 0.2864 ± 0.0379 | 0.2776 | 0.2367–0.4086 | [0.2687, 0.3042] |
| 600 | quantum_nystrom_svc_pca4 | 20 | 0.2688 ± 0.0200 | 0.2676 | 0.2257–0.3260 | [0.2595, 0.2782] |
| 600 | quantum_exact_svc_pca4 | 20 | 0.2765 ± 0.0247 | 0.2726 | 0.2396–0.3402 | [0.2649, 0.2880] |
| 600 | lightgbm_pca4 | 20 | 0.4970 ± 0.0234 | 0.5017 | 0.4544–0.5356 | [0.4861, 0.5080] |
| 600 | lightgbm_raw46 | 20 | 0.6584 ± 0.0259 | 0.6683 | 0.5936–0.7000 | [0.6463, 0.6705] |
| 1200 | classical_rbf_svm_pca4 | 20 | 0.2454 ± 0.0338 | 0.2481 | 0.1719–0.2967 | [0.2295, 0.2612] |
| 1200 | quantum_nystrom_svc_pca4 | 20 | 0.2197 ± 0.0284 | 0.2173 | 0.1650–0.2681 | [0.2064, 0.2330] |
| 1200 | quantum_exact_svc_pca4 | 20 | 0.2383 ± 0.0260 | 0.2331 | 0.2029–0.2895 | [0.2261, 0.2504] |
| 1200 | lightgbm_pca4 | 20 | 0.4325 ± 0.0143 | 0.4290 | 0.4093–0.4604 | [0.4258, 0.4392] |
| 1200 | lightgbm_raw46 | 20 | 0.6725 ± 0.0236 | 0.6687 | 0.6376–0.7073 | [0.6614, 0.6835] |
| 2400 | classical_rbf_svm_pca4 | 20 | 0.2688 ± 0.0229 | 0.2736 | 0.1987–0.2965 | [0.2581, 0.2795] |
| 2400 | quantum_nystrom_svc_pca4 | 20 | 0.2481 ± 0.0212 | 0.2535 | 0.1876–0.2772 | [0.2382, 0.2581] |
| 2400 | quantum_exact_svc_pca4 | 0 | NOT RUN | — | — | — |
| 2400 | lightgbm_pca4 | 20 | 0.4555 ± 0.0176 | 0.4534 | 0.4180–0.4912 | [0.4473, 0.4637] |
| 2400 | lightgbm_raw46 | 20 | 0.6597 ± 0.0168 | 0.6562 | 0.6332–0.6926 | [0.6518, 0.6675] |
| 4800 | classical_rbf_svm_pca4 | 20 | 0.2833 ± 0.0262 | 0.2850 | 0.2260–0.3283 | [0.2710, 0.2956] |
| 4800 | quantum_nystrom_svc_pca4 | 20 | 0.2451 ± 0.0283 | 0.2467 | 0.1670–0.3120 | [0.2319, 0.2584] |
| 4800 | quantum_exact_svc_pca4 | 0 | NOT RUN | — | — | — |
| 4800 | lightgbm_pca4 | 20 | 0.4707 ± 0.0128 | 0.4707 | 0.4498–0.4959 | [0.4647, 0.4766] |
| 4800 | lightgbm_raw46 | 20 | 0.6565 ± 0.0155 | 0.6532 | 0.6244–0.6874 | [0.6493, 0.6638] |

Exact quantum kernel SVC is run only through n=1,200 by protocol; higher cells are explicitly NOT RUN for that model. The table's sample size reflects completed values. Summary is descriptive; SD uses ddof=1. 95% t intervals use two-sided Student t intervals with df=n−1; they are not treated as independent-dataset generalization evidence. Full per-seed/per-model metrics, selected parameters and runtimes remain in verified result artifacts.

## Paired classical RBF versus Quantum Nyström

Across 80 matched cells, paired Macro-F1 difference Classical RBF-SVM minus Quantum Nyström-SVC has mean +0.0265, sample SD 0.0329 (n=80), 95% paired t interval [0.0192, 0.0338]. Classical RBF was higher in 67/80 cells. This is not a fully kernel-matched comparison: kernels and approximation procedures differ.

## Interpretation

Larger training size changes both sample count and quota-based class support. The primary question cannot be reduced to total n. In the observed 600-row setup, the rare quotas allocate only 10 Benign, 10 BruteForce, and 10 Malware examples; larger sizes follow the existing sampler and do not guarantee proportionate growth for every class. No claim of quantum advantage or broad inferential superiority follows.
