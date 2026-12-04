# E6 Clean Seed 42 — p=0.001 Readout Pilot Results

## Execution status

**COMPLETED.** The only executed condition in this task was E6 Clean Rare-Class, Seed 42, `p_0.001`. No other p value or seed was started. The run manifest reports `COMPLETED`; the output directory is `results/clean_revalidation/e6_rare_seed42_readout_p_0.001/`.

## Frozen protocol and clean provenance

The frozen configuration was used without changes: 600/1,000/5,000 train/validation/test samples; 46 raw features represented by the E1 train-fitted four-feature preprocessing; fixed nine-class order; four-qubit fidelity circuit; 16 analytic measurement outcomes; 16 synthetic landmarks; centralized Nyström SVC; balanced class weights; OVR decision function; and C grid `{0.1, 1, 5, 10}`.

The preflight passed and reported `output_exists=false`, zero split overlaps, transform-only use of the E1 preprocessor, no historical cache, no kernel/landmark/map computation, and no SVC fit during dry-run.

| Provenance item | p=0.001 run | Comparison with p=0 |
| --- | --- | --- |
| Config SHA-256 | `1195cf015984cd6edf19b0695736d5da7da5b3aabbe00fdb662a0e57f0c2b488` | Same |
| Clean manifest SHA-256 | `974ea39c0640e9700eb15677a4fee2625258ff5231ee4fb7e5b47ef5c129db0f` | Same |
| Train NPZ SHA-256 | `3b6adc3338258001fb06beb9bfbae319d4cc04097de3b711a0b4977dcfe6bacb` | Same |
| Validation NPZ SHA-256 | `d1518519627f0ed22aad28ce6b5204510ef0184b718bf89e212fc4ea49d18f44` | Same |
| Test NPZ SHA-256 | `3c3b39575b187d05f4c3249c6898d3c0565f3062651091f50fda45739545db92` | Same |
| E1 preprocessing SHA-256 | `eeb9e61955c470e70157e6cb5c5920f3bbefe00c56da22c2f344e2fc2f4d1644` | Same |
| Split overlap | 0 for every pair | Same verified clean splits |
| Train-only 64-row diagnostic subset SHA-256 | `740406dc933115abadc455725c6276bcc41ab7f200b1dffde8e1d4d523bd979e` | Same |

The clean manifest records the source CSV fingerprints; they are unchanged from the p=0 execution. The p=0 estimator was not loaded as an initialization for this run.

## Readout kernel and landmark identity

The executed condition uses the analytic likelihood for independent symmetric bit flips across four measurement bits:

`K_p(x,y) = Σ_z P(z|x,y) p^|z| (1-p)^(4-|z|)`.

At `p=0.001`, the recorded dispatch is nonzero analytic readout. Sixteen ideal outcome probabilities are weighted; this is not a random perturbation added after kernel construction. No finite-shot sampling, gate depolarizing noise, Gaussian client-update noise, or physical quantum hardware is involved. The code does not force the kernel diagonal to one. The observed p=0.001 Kmm diagonal is approximately 0.996006, as allowed by the analytic readout channel.

The synthetic landmark coordinates match the p=0 reference exactly:

- Count and shape: 16 × 4.
- Landmark SHA-256: `d078b36491f2b3d632d44a15e76a408cb865a29a2b9fbd6a5adf16c9b0989ae9` (same as p=0).
- p=0.001 kernel identity SHA-256: `b1b0e8a363a93151fb060af17515b83ed309e8f857ecad08c67fe081fba0dacc` (different from p=0).
- p-specific cache identity: recorded in the run result and includes p; historical/cross-p cache reuse was not used.
- Kmm SHA-256: `2c5cbacf118052d7ac921228e9c9f68790e4162a8b5aca762f2dbddc90d834d9` (different from p=0).
- Nyström transform SHA-256: `fd6333bdf4fe7148e49a4f0cfb5a72faa1a5d091ed63a8b75c541d020f02995c` (different from p=0).

The p-specific kernel and transform changes are expected when p changes. The same seed-specific landmarks and data remain fixed.

## Kernel and Nyström diagnostics

| Diagnostic | p=0.001 result |
| --- | ---: |
| Forward/reverse maximum absolute difference | 0.0004184894 |
| Kmm symmetry error after directional averaging | 0 |
| Kmm shape | 16 × 16 |
| Kmm diagonal range | 0.996005996001 – 0.996005996001 |
| Kmm minimum / maximum eigenvalue | 0.2271458729 / 4.4144683502 |
| Kmm negative eigenvalue count | 0 |
| Frozen eigenvalue threshold | 4.4144683502e-08 |
| Retained / discarded rank | 16 / 0 |
| Retained-spectrum condition number | 19.4345 |
| Feature dimension / finite values | 16 / PASS |
| Train Nyström Gram symmetry error | 0 |
| Train Nyström Gram minimum eigenvalue | -9.2045e-14 |
| Train Nyström Gram negative count below -1e-8 | 0 |
| Train Nyström Gram entropy effective rank | 1.531839 |
| Train-only 64-row Nyström approximation error | 0.352409 |

The frozen stabilization rule `max(1e-10, 1e-8 × max(lambda_max, 0))` was applied unchanged. The tiny negative train feature-Gram eigenvalue is at floating-point scale and is not below the recorded `-1e-8` diagnostic cutoff. It does not prove PSD of the full raw readout kernel.

The runner's approximation diagnostic used only the same deterministic 64 training rows as p=0. A separate post-run check on that subset's exact p=0.001 readout Gram gave: 64×64 shape, symmetry error 0, diagonal range 0.996005996001–0.996005996001, minimum eigenvalue `-5.44e-15`, maximum eigenvalue `48.5835`, zero eigenvalues below `-1e-8`, and entropy effective rank `2.175845`. This subset calculation used no validation or test rows. Approximation error is not a classification-quality guarantee.

## Validation C selection

Selection was validation fixed-nine Macro-F1; ties go to the smaller C. Balanced Accuracy was recorded but was not a tie-break.

| C | Validation Fixed-9 Macro-F1 | Validation Balanced Accuracy | Fit |
| ---: | ---: | ---: | --- |
| 0.1 | 0.067517 | 0.205556 | PASS |
| 1 | 0.079028 | 0.220556 | PASS |
| 5 | **0.156470** | 0.281525 | PASS |
| 10 | 0.151418 | **0.289858** | PASS |

Selected `C=5`. It matches p=0, but that match is the result of the validation procedure and was not imposed. The final estimator was refit on train using the selected C before test inference.

## Test results

| Metric | p=0.001 | p=0 | Δ (p=0.001 − p=0) |
| --- | ---: | ---: | ---: |
| Fixed-9 Macro-F1 | 0.146199 | 0.146114 | +0.000084 |
| Balanced Accuracy | 0.267171 | 0.267131 | +0.000039 |
| Accuracy | 0.155200 | 0.155000 | +0.000200 |
| Weighted-F1 | 0.081357 | 0.080956 | +0.000401 |

### Per-class metrics

| Class | Support | Precision | Recall | F1 | Recall Δ vs p=0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Benign | 100 | 0.314516 | 0.390000 | 0.348214 | 0 |
| DDoS | 2,825 | 0.590909 | 0.004602 | 0.009132 | +0.000354 |
| DoS | 501 | 0.136500 | 0.998004 | 0.240154 | 0 |
| Mirai | 300 | 0 | 0 | 0 | 0 |
| Recon | 453 | 0.339286 | 0.083885 | 0.134513 | 0 |
| Spoofing | 200 | 0.363636 | 0.020000 | 0.037915 | 0 |
| Web | 433 | 0.356083 | 0.277136 | 0.311688 | 0 |
| BruteForce | 100 | 0.084906 | 0.540000 | 0.146739 | 0 |
| Malware | 88 | 0.084211 | 0.090909 | 0.087432 | 0 |

Confusion matrix (rows = true, columns = predicted; the fixed class order above):

```text
[[39, 1, 4, 0, 9, 2, 11, 33, 1],
 [0, 13, 2782, 0, 18, 1, 0, 2, 9],
 [0, 1, 500, 0, 0, 0, 0, 0, 0],
 [0, 1, 294, 0, 0, 0, 0, 2, 3],
 [24, 3, 76, 0, 38, 0, 106, 177, 29],
 [33, 3, 5, 0, 20, 4, 43, 87, 5],
 [21, 0, 2, 0, 13, 4, 120, 235, 38],
 [2, 0, 0, 0, 12, 0, 30, 54, 2],
 [5, 0, 0, 0, 2, 0, 27, 46, 8]]
```

Independent recomputation from the confusion matrix yields Accuracy `0.1552`, Balanced Accuracy `0.2671707024`, Fixed-9 Macro-F1 `0.1461986118`, and Weighted-F1 `0.0813567822`, matching stored metrics within floating-point rounding. DDoS recall increased by one correctly classified test row; all other class recalls were unchanged at the reported precision. The classifier still predicts no Mirai samples, while most DDoS samples are assigned to DoS. These are performance observations, not technical failure conditions.

## Estimator, cache, output, and runtime integrity

- Selected C: 5; selected-state and final-test-state hashes match.
- Selected/final estimator-state SHA-256: `cc3c848bc96588c8ee3193dc3a13a6e364dbac88d422d563ed51af1f0098fc8e`.
- Reloaded persisted estimator state independently matches the recorded state hash.
- Estimator file SHA-256: `c741d089f85d03a99f8479cea8d8b7c0d1a89aea2ba0b5ba639e2523acf40ba8`.
- Results file SHA-256: `1047b691a3ebcb2e6c6d87997c211f420a93d1795c4204218213809ef5f679e9`.
- Run manifest SHA-256: `fce7876a1a8e2f2b56b8c8abef4c56285489cd31157caa3cd1f80ee8b3f3fe93`.
- Output contains `results.json`, `run_manifest.json`, and `selected_estimator.pkl`; the p=0 output remains separate and unchanged.
- Historical cache use: false. The readout-specific kernel/cache identity differs from p=0.
- Test labels were not used for model selection.
- End-to-end runtime: 6.6879 seconds. Peak memory was not recorded and is not inferred.

The serialized estimator contains model parameters and should be treated as a restricted artifact, not as a public-release-safe file.

## Scientific interpretation and next-condition readiness

On this single seed and one execution, p=0.001 changed the p-specific kernel and Nyström transform as expected. The selected C happened to remain 5. Test metrics changed only slightly, with Macro-F1 increasing by 0.000084 and Balanced Accuracy by 0.000039. These small differences are descriptive for this run; they do not establish a general readout-noise robustness trend, monotonicity, or causality. Re-selection of C at each p is part of the frozen validation-controlled procedure and contributes to the comparison. No finite-shot, hardware, gate-noise, federated-update-noise, or privacy guarantee is evaluated.

**Technical status: COMPLETED / PASS.** The next E6 condition is **READY for a separate preflight and authorization**. No further p value or seed was run in this task.
