# E6 Clean Seed 42 — p=0 Pilot Results

## Execution status

**COMPLETED** — the single requested E6 Clean Rare-Class condition, Seed 42 / `p_0`, completed. No other seed or readout probability was run.

The execution used the frozen configuration and wrote only to `results/clean_revalidation/e6_rare_seed42_readout_p_0/`. The run manifest records status `COMPLETED`, runtime 4.8203 seconds, and `test_used_for_model_selection: false`.

## Clean data verification and frozen protocol

The run used the centralized SVC on quantum Nyström features, 16 synthetic landmarks, four PCA model features, nine fixed classes, and validation-only selection over `C ∈ {0.1, 1, 5, 10}`. Readout probability was 0. No finite-shot sampling, gate depolarizing noise, federated update noise, or physical quantum hardware was used.

Hashes were recalculated from the actual files and recorded in the run artifacts:

| Artifact | SHA-256 | Check |
| --- | --- | --- |
| Config | `1195cf015984cd6edf19b0695736d5da7da5b3aabbe00fdb662a0e57f0c2b488` | PASS |
| Clean manifest | `974ea39c0640e9700eb15677a4fee2625258ff5231ee4fb7e5b47ef5c129db0f` | PASS |
| Train NPZ | `3b6adc3338258001fb06beb9bfbae319d4cc04097de3b711a0b4977dcfe6bacb` | PASS |
| Validation NPZ | `d1518519627f0ed22aad28ce6b5204510ef0184b718bf89e212fc4ea49d18f44` | PASS |
| Test NPZ | `3c3b39575b187d05f4c3249c6898d3c0565f3062651091f50fda45739545db92` | PASS |
| E1 preprocessing | `eeb9e61955c470e70157e6cb5c5920f3bbefe00c56da22c2f344e2fc2f4d1644` | PASS |

Source CSV fingerprints recorded by the clean manifest: train `ede08dc57e57369fcf35a2b1ea81b81bad0a9a2ad91bc08eceb646bd89117b04`; validation `b13775e87ef64c8dd66c910d4585323f99b1209f2508c75a0a0a8d584caf20d8`; test `15aeb1f47a7bd3e3fc394d18d7b196b3640329abaae65d5220df4def6119bfc6`. The E1 run manifest SHA-256 is `641d5e329ffa78657e2503efbdb7414f4607405e637a5fd6ce616e8f17fe005f`.

The supplied expected clean-manifest value in the request was shorter than a SHA-256 digest and did not match the actual manifest. The full 64-character digest above was independently computed and matched the clean artifact and E1 provenance; the shortened value was treated as a request typo, not as a data-integrity pass criterion. The run verified 600/1,000/5,000 rows, 46 raw features to four preprocessed features, nine-class ordering, train-only preprocessing, feature identity, and zero split overlap. No historical cache was used.

## Readout identity and kernel construction

The implementation uses the analytic four-bit readout channel. At `p=0`, only the all-zero measurement outcome has nonzero weight, so the kernel reduces to the ideal all-zero outcome probability, `P(0000 | x,y)`. The runtime path passed the implementation's p=0 identity check. It used 16 measurement outcomes and four measurement bits; it did not use shots or add random perturbations to the kernel.

The deterministic synthetic landmark coordinates were independently regenerated under the configured seed policy and their hash matched the run manifest:

- Landmark count and shape: 16 × 4.
- Landmark SHA-256: `d078b36491f2b3d632d44a15e76a408cb865a29a2b9fbd6a5adf16c9b0989ae9`.
- Kernel identity: `470364276ba6a36a8ce94e42ae3393b1338510b7ab179334addc355fe73b8861`.
- Kmm SHA-256: `3951af39f25f9ae5e61f0ac893908b73d4b5811f717a56a49b8413ad985ecefd`.
- Nyström transform SHA-256: `7c798d302ba7871b3532883399fe9748140b1e05b282994768495e7223f139ed`.
- p-specific cache identity: `ce0b8841ffff9f807818ca1ea488c615f91c73b80fb516ec9cd97bedb9575414`.

### Kernel and Nyström diagnostics

| Diagnostic | Recorded result |
| --- | ---: |
| Forward/reverse max absolute difference | 0 |
| Kmm symmetry error | 0 |
| Kmm diagonal range | 0.999999999999998 – 1.0000000000000009 |
| Kmm minimum / maximum eigenvalue | 0.2282149734 / 4.4278481352 |
| Kmm negative eigenvalues | 0 |
| Frozen eigenvalue threshold | 4.4278481352e-08 |
| Retained / discarded rank | 16 / 0 |
| Retained-spectrum condition number | 19.4021 |
| Feature dimension | 16 |
| Finite-value check | PASS |
| Train Nyström Gram symmetry error | 0 |
| Train Nyström Gram minimum eigenvalue | -1.2505e-13 |
| Train Nyström Gram negative count below -1e-8 | 0 |
| Train Nyström Gram entropy effective rank | 1.5322 |
| Train-only 64-row relative Frobenius approximation error | 0.35275 |

The frozen threshold `max(1e-10, 1e-8 × max(lambda_max, 0))` was recorded and not changed. The tiny negative eigenvalue of the feature Gram matrix is at floating-point scale and is not below the configured `-1e-8` diagnostic cutoff. This feature-Gram result does not establish that every possible full raw readout Gram matrix is PSD.

As an additional read-only diagnostic, the exact raw p=0 kernel was evaluated on the same deterministic 64-row **training-only** diagnostic subset (not on the full training Gram and not on test rows). Its 64×64 Gram had symmetry error 0, diagonal range approximately 1, minimum eigenvalue `-9.79e-15`, and zero eigenvalues below `-1e-8`; entropy effective rank was 2.1763. The subset index hash `740406dc933115abadc455725c6276bcc41ab7f200b1dffde8e1d4d523bd979e` matches the recorded diagnostic subset. These subset diagnostics do not replace a full-data PSD claim.

## Validation selection

Selection used validation fixed-nine Macro-F1, with ties broken by smaller C. Validation Balanced Accuracy was recorded but was not a tie-break criterion.

| C | Validation Fixed-9 Macro-F1 | Validation Balanced Accuracy | Fit |
| ---: | ---: | ---: | --- |
| 0.1 | 0.067517 | 0.205556 | PASS |
| 1 | 0.079028 | 0.220556 | PASS |
| 5 | **0.156470** | 0.281525 | PASS |
| 10 | 0.149835 | **0.288747** | PASS |

Selected `C=5`, the highest validation Macro-F1. Test results were evaluated after selection and did not feed model choice.

## Test results

| Metric | Value |
| --- | ---: |
| Accuracy | 0.155000 |
| Balanced Accuracy | 0.267131 |
| Fixed-9 Macro-F1 | 0.146114 |
| Weighted-F1 | 0.080956 |

Fixed class order: Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware.

| Class | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Benign | 100 | 0.314516 | 0.390000 | 0.348214 |
| DDoS | 2,825 | 0.571429 | 0.004248 | 0.008433 |
| DoS | 501 | 0.136463 | 0.998004 | 0.240096 |
| Mirai | 300 | 0 | 0 | 0 |
| Recon | 453 | 0.339286 | 0.083885 | 0.134513 |
| Spoofing | 200 | 0.363636 | 0.020000 | 0.037915 |
| Web | 433 | 0.356083 | 0.277136 | 0.311688 |
| BruteForce | 100 | 0.084906 | 0.540000 | 0.146739 |
| Malware | 88 | 0.084211 | 0.090909 | 0.087432 |

Confusion matrix (rows = true class, columns = predicted class, in the fixed order above):

```text
[[39, 1, 4, 0, 9, 2, 11, 33, 1],
 [0, 12, 2783, 0, 18, 1, 0, 2, 9],
 [0, 1, 500, 0, 0, 0, 0, 0, 0],
 [0, 1, 294, 0, 0, 0, 0, 2, 3],
 [24, 3, 76, 0, 38, 0, 106, 177, 29],
 [33, 3, 5, 0, 20, 4, 43, 87, 5],
 [21, 0, 2, 0, 13, 4, 120, 235, 38],
 [2, 0, 0, 0, 12, 0, 30, 54, 2],
 [5, 0, 0, 0, 2, 0, 27, 46, 8]]
```

The confusion-matrix row supports match the clean test supports. Metrics independently recomputed from this matrix agree with the stored results within floating-point rounding (Macro-F1 `0.14611447942060657`; Balanced Accuracy `0.2671313709899123`; Accuracy `0.155`; Weighted-F1 `0.08095576918049911`). The classifier predicts no Mirai samples. DDoS recall is very low while nearly all DoS samples are correctly recalled; these are observed performance limitations, not by themselves execution failures.

## Estimator integrity, output, and runtime

- Selected estimator state SHA-256: `3e156458001af9bd9d6d943ce65a35935158cba8ed80f947679e7d11d4dcdcd4`.
- Final-test estimator state SHA-256: same; persisted state was independently loaded and matched.
- Estimator file SHA-256: `64bad8ec40cd217d7f14f03f549e3c641a1b39852ffaed6db6d02dcf93ea6a8b`.
- Results file SHA-256: `25a264a0be2440bbdc4a07acaade3c2bdffe272c38f7ac4bdddefe134d1da447`.
- Output contains only `results.json`, `run_manifest.json`, and `selected_estimator.pkl`; no historical cache was used and no existing result was overwritten.
- Runtime: 4.8203 seconds end-to-end in the local run (recorded fit/kernel component timings are in `results.json`).
- Communication bytes: not applicable to this centralized E6 SVC run.
- Peak process memory and kernel-evaluation count: not recorded; not inferred.

The estimator pickle contains model parameters and should be treated as a restricted artifact rather than a public-release-safe file.

## Context and scientific limits

For descriptive context only, E1 Rare-Class Seed 42 reported centralized QKSVM Macro-F1 `0.125455` / Balanced Accuracy `0.276329`, and PCA4 RBF-SVM `0.140382` / `0.287711`. E2's centralized Nyström SVC reported Macro-F1 `0.146199` / Balanced Accuracy `0.267171`. E6 p=0 is a separate readout-kernel/Nyström/SVC pipeline; these numbers are not a matched model comparison and do not establish quantum advantage.

The historical E6 p=0 record is also not a clean-data reference. It reports different test support for at least Malware (89 versus 88 in the clean artifact) and differs materially in its stored test outcomes. Its result is therefore not pooled or treated as a target. Historical/clean sample and protocol differences preclude attributing the performance gap to readout noise or the model alone.

This is one seed and one p=0 condition. It validates the clean ideal-readout execution path, not robustness across readout probabilities, seeds, hardware, finite shots, gate noise, or deployed systems. The 64-row approximation diagnostic is train-only and does not predict classification quality. No general performance, causal, privacy, or quantum-advantage claim follows from this pilot.

## Decision for the next E6 condition

**READY for the next separately authorized E6 condition**, subject to a fresh preflight, output-absence check, and the same frozen protocol. This is a readiness assessment only; no additional condition or seed was started here.
