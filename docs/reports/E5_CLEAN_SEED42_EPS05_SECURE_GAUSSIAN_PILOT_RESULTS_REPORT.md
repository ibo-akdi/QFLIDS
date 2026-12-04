# E5 Clean Seed 42 ε=0.5 Secure Gaussian Pilot Results

## Execution status

**COMPLETED.** The sole requested condition, Seed 42 `eps_0.5`, completed successfully. The validation-selected checkpoint was round 2. No retry, resume, or other E5 condition was run. The existing raw-off and clip-only runs were read-only references.

## Frozen protocol and preflight

The run used CICIoT2023 Rare-Class Clean (600 train, 1,000 validation, 5,000 test), seed 42, class-wise Dirichlet α=1.0, three clients with full 3/3 participation, uniform aggregation, fixed four-qubit fidelity kernel, synthetic landmarks, Nyström rank 16, kernel subsample 64, SGD, Crammer–Singer, three local epochs, learning rate 0.20, regularization 0.20 and at most five rounds. Frozen config SHA-256: `e222620276406a5dd8984b45c8e382d7828b19deb33a2d5cb7a32e71ee175e7f`. The preflight returned `PREFLIGHT_VALIDATED_NOT_RUN`, confirmed the target output did not exist, all three pairwise split-overlap counts were zero, and confirmed that training, Gaussian sampling, kernel computation, landmark generation and output creation had not occurred during dry-run.

Clean manifest SHA-256: `974ea39c0640e9700eb15677a4fee2625258ff5231ee4fb7e5b47ef5c129db0f`. E1 preprocessing SHA-256: `eeb9e61955c470e70157e6cb5c5920f3bbefe00c56da22c2f344e2fc2f4d1644`. E3 α=1 partition fingerprint: `b397a5a0c2159a176cddcb326ba0f2d718702d4cdcc75087c905aa5cea2fc7e3`; client sizes: **103 / 215 / 282**. Legacy cache use was false.

## Matched provenance against raw-off and clip-only

The eps=0.5 run matches both prior Seed 42 arms on clean manifest and train/validation/test NPZ hashes, source CSV hashes, E1 manifest/preprocessor/encoded fingerprints, E3 alpha-1 manifest and partition fingerprint. Result provenance also matches on dataset fingerprint (`d814820f2c10c6aff21abe3cd8f375e204597ad72c06d6b1b58f6c166675d864`), synthetic landmark SHA-256 (`1d85d5f96f74829a187826efacf11e5d250c7cab3cee78b3ad70e4e2db1e017a`), Nyström transform SHA-256 (`95224be3d07dff32a14fbee2286f08f976645112043bc01657b8c1f0ebcb9dd3`), initial classifier state (`3fdab9c0e489`), effective rank 16, uniform aggregation and three clients. The clean config hash is identical across all three conditions. The intended change in this arm is the clipped-and-noised client update mechanism; post-round states are not expected to match the non-noisy arms.

## Secure Gaussian mechanism and accounting

The run manifest records `privacy_mode=dp`, `rng_mode=secure_os_backed_SystemRandom`, clipping enabled with **C=1.0**, Gaussian noise enabled, target total ε **0.5**, target total δ **1×10⁻⁵**, five rounds, per-round ε **0.1**, per-round δ **2×10⁻⁶**, sensitivity upper bound **2C=2.0**, basic composition, and no sampling amplification. The runtime-calibrated Gaussian standard deviation is **σ=69.388921145489**, consistent with the frozen expected value 69.3889211455 within the specified tolerance. Sigma was obtained through the analytic calibration code rather than hard-coded in the run configuration.

Code-path inspection of `src/federation.py` confirms the operation order: local SGD produces coefficient and bias deltas; `privatize_client_model_delta` applies joint L2 clipping; the analytic Gaussian calibrator computes σ; the secure branch obtains draws through `secrets.SystemRandom()`; noise is added to the clipped coefficient/bias deltas; then the client contribution reaches the server. The noisy result is not clipped again. The manifest records the secure dispatch from this actual execute run, not merely from a mock test. This is software-path evidence, not independent OS entropy attestation.

The reported accounting is a target client-update transcript calculation under its stated replacement-adjacency, sensitivity and basic-composition assumptions. It is **not** an end-to-end system DP guarantee: preprocessing, validation/checkpoint selection, test summaries and model/checkpoint release are not thereby covered. There is no secure aggregation, no DP-SGD, and no record-level DP claim. Secure RNG usage alone does not establish an implementation-level or deployment-level formal guarantee.

## Aggregation, rounds and checkpoint

Every round records three equal weights `[1/3, 1/3, 1/3]` (sum 1) and effective Nyström rank 16. Validation checkpoint selection used fixed-9 Macro-F1, then Balanced Accuracy, then earlier round. Round 2 was selected with validation Macro-F1 **0.044089143** and validation Balanced Accuracy **0.136111111**. Test data were not used for selection.

| Round | Validation fixed-9 Macro-F1 | Validation Balanced Accuracy | Effective Nyström rank | Aggregation weights |
|---:|---:|---:|---:|---|
| 1 | 0.008349390 | 0.108333333 | 16 | [1/3, 1/3, 1/3] |
| 2 | 0.044089143 | 0.136111111 | 16 | [1/3, 1/3, 1/3] |
| 3 | 0.010436553 | 0.077777778 | 16 | [1/3, 1/3, 1/3] |
| 4 | 0.007189542 | 0.091666667 | 16 | [1/3, 1/3, 1/3] |
| 5 | 0.005256870 | 0.061111111 | 16 | [1/3, 1/3, 1/3] |

The immutable checkpoint is `selected_validation_checkpoint_round_02.pkl`. Full checkpoint SHA-256 **`c53c81f13a6434fc01f0a64e0ad7fe1abb00c976eb95db90f1911be942e8e7fb`** matches both the result and run manifest. Selected and final-test model-state hash prefixes (12 hexadecimal characters) both equal **`e170d9461748`**. The checkpoint context includes provenance and selected validation summary; it contains model parameters and must remain a restricted artifact. It is not a publicly releasable model protected by an end-to-end DP claim.

## Test metrics and confusion-matrix check

Metrics below were independently recalculated from the stored 9×9 confusion matrix and match the stored values.

| Metric | ε=0.5 | Clip-only | Δ vs clip-only | Raw-off | Δ vs raw-off |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.040000 | 0.156000 | -0.116000 | 0.156000 | -0.116000 |
| Balanced Accuracy | 0.121111 | 0.232352 | -0.111240 | 0.232352 | -0.111240 |
| Fixed-9 Macro-F1 | 0.032430 | 0.126699 | -0.094269 | 0.126699 | -0.094269 |
| Weighted-F1 | 0.007258 | 0.091263 | -0.084005 | 0.091263 | -0.084005 |

Primary comparison is against clip-only because it shares the clipping intervention without Gaussian noise. This is one seed and one secure RNG realization; differences are descriptive and not statistically generalizable.

| Class | Test support | Precision | Recall | F1 | Clip-only recall | Recall Δ vs clip-only |
|---|---:|---:|---:|---:|---:|---:|
| Benign | 100 | 0.285714 | 0.180000 | 0.220859 | 0.020000 | +0.160000 |
| DDoS | 2825 | NR (no predictions) | 0.000000 | 0.000000 | 0.012743 | -0.012743 |
| DoS | 501 | NR (no predictions) | 0.000000 | 0.000000 | 0.900200 | -0.900200 |
| Mirai | 300 | NR (no predictions) | 0.000000 | 0.000000 | 0.176667 | -0.176667 |
| Recon | 453 | NR (no predictions) | 0.000000 | 0.000000 | 0.359823 | -0.359823 |
| Spoofing | 200 | 0.036947 | 0.910000 | 0.071011 | 0.110000 | +0.800000 |
| Web | 433 | NR (no predictions) | 0.000000 | 0.000000 | 0.023095 | -0.023095 |
| BruteForce | 100 | NR (no predictions) | 0.000000 | 0.000000 | 0.000000 | +0.000000 |
| Malware | 88 | 0.000000 | 0.000000 | 0.000000 | 0.488636 | -0.488636 |

The classifier predicted no DDoS, DoS, Mirai, Recon, Web, BruteForce or Malware examples; their precision is undefined and shown as NR, while recall/F1 are zero. It predicted predominantly Spoofing (recall 0.91, support 200) and detected Benign with recall 0.18. This collapse is a measured utility outcome, not a technical execution failure: the run and all stored metrics were finite, and provenance/checkpoint validations passed.

### Confusion matrix (rows: true class; columns: predicted class)

| True \ Predicted | Benign | DDoS | DoS | Mirai | Recon | Spoofing | Web | BruteForce | Malware |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benign | 18 | 0 | 0 | 0 | 0 | 80 | 0 | 0 | 2 |
| DDoS | 0 | 0 | 0 | 0 | 0 | 2825 | 0 | 0 | 0 |
| DoS | 0 | 0 | 0 | 0 | 0 | 501 | 0 | 0 | 0 |
| Mirai | 0 | 0 | 0 | 0 | 0 | 300 | 0 | 0 | 0 |
| Recon | 17 | 0 | 0 | 0 | 0 | 436 | 0 | 0 | 0 |
| Spoofing | 14 | 0 | 0 | 0 | 0 | 182 | 0 | 0 | 4 |
| Web | 7 | 0 | 0 | 0 | 0 | 422 | 0 | 0 | 4 |
| BruteForce | 4 | 0 | 0 | 0 | 0 | 95 | 0 | 0 | 1 |
| Malware | 3 | 0 | 0 | 0 | 0 | 85 | 0 | 0 | 0 |

Fixed class order: Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware.

## Runtime, communication and artifact safety

End-to-end runtime was **41.367 s**; reported round-training time sum was **10.181 s**. Serialized in-process communication accounting was **37746 upload bytes**, **61815 download bytes**, **99561 total bytes**. This is not a physical network measurement.

The result JSON, run manifest, config snapshot and checkpoint context were checked. The text artifacts contain no raw update tensors, noise vector/sample, RNG seed/state, client update norm list, pre-clipping norm, per-client clipping scale or private metadata fields. The manifest records `client_private_diagnostics_persisted=false`. This artifact scan is a check of these files, not a proof of absence of all privacy leakage. The checkpoint itself remains restricted.

## Interpretation and remaining E5 readiness

At ε=0.5, this single realized run selected round 2 and produced fixed-9 Macro-F1 **0.032430** and Balanced Accuracy **0.121111**, below the clip-only reference (Δ Macro-F1 **-0.094269**, Δ BA **-0.111240**). The classifier's concentration on Spoofing and failure to predict several classes should be reported plainly. These results do not establish a general privacy–utility curve, a formal end-to-end DP guarantee, or a causal law from epsilon to performance. No ε=1, 2 or 5 condition was run.

**Technical pilot status: COMPLETED.** This confirms the secure Gaussian software path operated for the requested run according to the code and recorded dispatch. **Remaining E5 conditions are NOT YET VALIDATED by this single pilot.** Each further epsilon/seed condition requires its own authorized execution and validation; this report does not start them.
