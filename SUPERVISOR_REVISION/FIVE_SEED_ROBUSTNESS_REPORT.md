# Five-seed robustness report

## Scope and interval method

Five-seed comparison is restricted to the 600-row Rare-Class clean setup and the matched four-feature Classical RBF-SVM and Quantum Nyström-SVC, plus the exact-kernel and LightGBM controls. Means and SDs use sample SD (`ddof=1`). The 95% confidence intervals below use a two-sided Student t interval with df=4 (critical value 2.776445), and are descriptive across five seed runs; the seeds share one source dataset pool.

| Model | Metric | Mean | Sample SD | Min | Max | 95% t CI |
|---|---|---:|---:|---:|---:|---:|
| Classical RBF-SVM PCA4 | macro_f1_fixed_9 | 0.2046 | 0.0479 | 0.1511 | 0.2730 | [0.1452, 0.2641] |
| Classical RBF-SVM PCA4 | balanced_accuracy | 0.2989 | 0.0272 | 0.2603 | 0.3359 | [0.2651, 0.3328] |
| Quantum Nyström-SVC PCA4 | macro_f1_fixed_9 | 0.1697 | 0.0340 | 0.1461 | 0.2285 | [0.1275, 0.2120] |
| Quantum Nyström-SVC PCA4 | balanced_accuracy | 0.2844 | 0.0246 | 0.2667 | 0.3260 | [0.2539, 0.3150] |
| Exact quantum-kernel SVC PCA4 | macro_f1_fixed_9 | 0.1993 | 0.0432 | 0.1520 | 0.2482 | [0.1456, 0.2530] |
| Exact quantum-kernel SVC PCA4 | balanced_accuracy | 0.2892 | 0.0293 | 0.2697 | 0.3402 | [0.2529, 0.3255] |
| LightGBM PCA4 | macro_f1_fixed_9 | 0.5087 | 0.0173 | 0.4849 | 0.5324 | [0.4872, 0.5302] |
| LightGBM PCA4 | balanced_accuracy | 0.5078 | 0.0150 | 0.4874 | 0.5274 | [0.4892, 0.5264] |
| LightGBM raw46 | macro_f1_fixed_9 | 0.6683 | 0.0368 | 0.6029 | 0.6908 | [0.6225, 0.7140] |
| LightGBM raw46 | balanced_accuracy | 0.6570 | 0.0357 | 0.5936 | 0.6799 | [0.6127, 0.7013] |

These intervals do not establish independent-dataset generalization and should not be interpreted as formal inferential evidence beyond the sampled CICIoT2023 pool. The new seed sample artifacts and preprocessing are independently recorded; old E1 results remain unchanged. Model seed controls SVC randomness; secure E5 RNG repeats are analyzed separately.
