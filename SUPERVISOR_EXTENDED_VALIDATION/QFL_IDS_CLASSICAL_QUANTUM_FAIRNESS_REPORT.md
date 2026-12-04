# Classical–quantum fairness and comparison report

## Compared model families

Classical RBF-SVM PCA4 and Quantum Nyström-SVC PCA4 use the same four-dimensional preprocessed input and matched seed/size test data, but use different kernel constructions and the latter uses rank-16 synthetic landmark approximation. Thus input dimension/sample identity are controlled; kernel family and approximation are not. Exact Quantum Kernel SVC is a distinct method and was limited to n≤1,200. LightGBM PCA4 and Raw46 are additional references with different model classes and feature counts.

## Results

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

Paired Macro-F1 gap across 80 matched rows is +0.0265 ± 0.0329 (classical minus quantum, mean ± sample SD); positive in 67/80. The comparison is descriptive and not a claim that kernel approximation alone causes the gap. A classical RBF Nyström control with a matched landmark/rank protocol remains a useful future ablation but was not part of this frozen matrix.

## Main conclusion

Evidence supports technical feasibility of integrating a fixed four-qubit fidelity kernel into the federated IDS pipeline, while the tested classical models generally deliver stronger classification utility in the available small-data evidence. It does not establish quantum advantage or a universal classical superiority theorem.
