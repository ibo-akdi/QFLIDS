# E5 Clean Privacy: Three-Seed, Six-Condition Results

**Status: 18/18 COMPLETED and artifact-validated.** This report covers the three already completed Seed 42 pilots and the 15 additional runs completed sequentially in this task. No condition was retried or resumed, and no E6–E9 experiment was started.

## 1. Scientific question and claim boundary

The frozen E5 question is how classification utility changes under specified client model-update clipping and Gaussian perturbation conditions. The experiment evaluates `raw_off`, `clip_only`, and four target-epsilon secure Gaussian arms. The epsilon values are target accounting inputs for a fixed-client model-update transcript under the declared replacement-adjacency, sensitivity and basic-composition assumptions. They are **not** empirical estimates and do not establish an end-to-end or deployment-level DP guarantee.

This is not DP-SGD, secure aggregation, record-level DP, a privacy-leakage attack study, or a demonstration of physical client isolation. Validation/checkpoint selection, preprocessing, released metrics and model checkpoints are outside an end-to-end DP guarantee. The computation is a single-process software simulation.

## 2. Frozen protocol and data integrity

All 18 runs used the frozen configuration SHA-256 `e222620276406a5dd8984b45c8e382d7828b19deb33a2d5cb7a32e71ee175e7f`: CICIoT2023 Rare-Class Clean; 600 train, 1,000 validation and 5,000 test records; class-wise Dirichlet α=1.0; three clients, all participating each round; uniform aggregation; fixed four-qubit fidelity kernel; synthetic landmarks; Nyström rank 16; kernel subsample 64; SGD with Crammer–Singer; learning rate 0.20; regularization 0.20; three local epochs and at most five rounds. The primary metric is fixed-nine-class Macro-F1; Balanced Accuracy is secondary. Checkpoint selection used validation fixed-9 Macro-F1, then validation Balanced Accuracy, then the earlier round. Test data were not used for selection.

Each run manifest is `COMPLETED`; clean manifests, NPZ/source fingerprints, E1 preprocessing, E3 alpha-1 partition, selected checkpoint and test-state provenance were checked. Split overlaps were zero in preflight. All six conditions within each seed share the same dataset, preprocessing, client partition, class supports, kernel/landmark, Nyström transform and initial model-state fingerprint. Different seeds are different samples drawn from the same CICIoT2023 source pool, not independent datasets.

| Seed | Client sizes | Partition fingerprint |
|---:|---|---|
| 42 | 103 / 215 / 282 | `b397a5a0c2159a176cddcb326ba0f2d718702d4cdcc75087c905aa5cea2fc7e3` |
| 123 | 162 / 359 / 79 | `870f115855f775945af8dc5d6667e40d6401523ae7b6e01b8518a4cf15dda53d` |
| 2026 | 292 / 162 / 146 | `7747bf960c23e410daa94179d3d22a2194b3b7aeec53752c2d9024b7b1130e88` |

## 3. Conditions and mechanism dispatch

| Condition | Clipping | Gaussian noise | Target ε | Interpretation |
|---|---|---|---:|---|
| `raw_off` | Off | Off | null | Utility reference; no DP claim |
| `clip_only` | On, C=1 | Off | null | Clipping-only diagnostic; not DP |
| `eps_0.5` | On, C=1 | Secure Gaussian | 0.5 | Target client-update accounting arm |
| `eps_1` | On, C=1 | Secure Gaussian | 1 | Target client-update accounting arm |
| `eps_2` | On, C=1 | Secure Gaussian | 2 | Target client-update accounting arm |
| `eps_5` | On, C=1 | Secure Gaussian | 5 | Target client-update accounting arm |

For the Gaussian arms, execution manifests record `dp` dispatch, secure OS-backed `SystemRandom`, C=1, Gaussian perturbation, five rounds, full participation, basic composition and no sampling amplification. In the code path, the joint coefficient/bias update is clipped before analytic Gaussian noise is sampled and added; the noisy update is not clipped a second time.

| Condition | Total target ε | Per-round ε | Per-round δ | Sensitivity bound | Runtime-calibrated σ |
|---|---:|---:|---:|---:|---:|
| eps_0.5 | 0.5 | 0.100 | 2.00e-06 | 2.0 | 69.3889211455 | secure_os_backed_SystemRandom |
| eps_1 | 1.0 | 0.200 | 2.00e-06 | 2.0 | 36.4183752236 | secure_os_backed_SystemRandom |
| eps_2 | 2.0 | 0.400 | 2.00e-06 | 2.0 | 19.0983909338 | secure_os_backed_SystemRandom |
| eps_5 | 5.0 | 1.000 | 2.00e-06 | 2.0 | 8.1611864312 | secure_os_backed_SystemRandom |

For `raw_off` and `clip_only`, target ε, target δ, sigma and privacy accounting are null. Clipping-only is not labelled DP. Secure RNG dispatch is evidenced by the actual run records and code path; this is not independent operating-system entropy attestation or a proof of formal system privacy.

## 4. Per-run results, checkpoint selection and costs

All 18 runs passed checks for completed status, fixed config, seed-specific partition, five finite validation records, uniform weights `[1/3, 1/3, 1/3]` in each round, effective Nyström rank 16, validation-selected checkpoint, full checkpoint SHA-256 and selected/final model-state hash equality. Checkpoint file hashes are recorded in each condition's `run_manifest.json` and `results.json`; model-state hashes are distinct 12-character prefixes and were not confused with file hashes. The selected checkpoint was finite and its stored round matched the manifest. The checkpoint artifacts contain model parameters and remain restricted.

| Seed | Condition | Fixed-9 Macro-F1 | Balanced Accuracy | Accuracy | Weighted-F1 | Selected round | Runtime (s) | Upload bytes | Download bytes | Total bytes |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | raw_off | 0.126699 | 0.232352 | 0.156000 | 0.091263 | 5 | 37.68 | 38621 | 61815 | 100436 |
| 42 | clip_only | 0.126699 | 0.232352 | 0.156000 | 0.091263 | 5 | 32.67 | 38621 | 61815 | 100436 |
| 42 | eps_0.5 | 0.032430 | 0.121111 | 0.040000 | 0.007258 | 2 | 41.37 | 37746 | 61815 | 99561 |
| 42 | eps_1 | 0.085721 | 0.186628 | 0.133600 | 0.062592 | 1 | 38.33 | 37746 | 61815 | 99561 |
| 42 | eps_2 | 0.031341 | 0.125664 | 0.066200 | 0.016405 | 2 | 28.41 | 37746 | 61815 | 99561 |
| 42 | eps_5 | 0.025557 | 0.112222 | 0.100400 | 0.021490 | 5 | 40.91 | 37746 | 61815 | 99561 |
| 123 | raw_off | 0.098495 | 0.185468 | 0.144400 | 0.066666 | 1 | 43.32 | 38626 | 61815 | 100441 |
| 123 | clip_only | 0.098495 | 0.185468 | 0.144400 | 0.066666 | 1 | 30.31 | 38626 | 61815 | 100441 |
| 123 | eps_0.5 | 0.063666 | 0.165039 | 0.144000 | 0.053923 | 5 | 26.44 | 37746 | 61815 | 99561 |
| 123 | eps_1 | 0.043317 | 0.114906 | 0.030200 | 0.015106 | 1 | 27.64 | 37746 | 61815 | 99561 |
| 123 | eps_2 | 0.044299 | 0.139394 | 0.068200 | 0.016594 | 1 | 26.74 | 37746 | 61815 | 99561 |
| 123 | eps_5 | 0.044922 | 0.120019 | 0.045600 | 0.017814 | 2 | 28.00 | 37746 | 61815 | 99561 |
| 2026 | raw_off | 0.139938 | 0.258260 | 0.153200 | 0.119169 | 5 | 26.96 | 38591 | 61815 | 100406 |
| 2026 | clip_only | 0.139938 | 0.258260 | 0.153200 | 0.119169 | 5 | 32.83 | 38591 | 61815 | 100406 |
| 2026 | eps_0.5 | 0.099612 | 0.123018 | 0.564200 | 0.416186 | 5 | 30.83 | 37746 | 61815 | 99561 |
| 2026 | eps_1 | 0.041813 | 0.095357 | 0.052400 | 0.043805 | 1 | 29.86 | 37746 | 61815 | 99561 |
| 2026 | eps_2 | 0.069284 | 0.194078 | 0.100200 | 0.042407 | 1 | 33.57 | 37746 | 61815 | 99561 |
| 2026 | eps_5 | 0.046452 | 0.130305 | 0.092800 | 0.021141 | 2 | 34.16 | 37746 | 61815 | 99561 |

Communication values are serialized in-process message accounting, not a physical network measurement. Runtime is from a single local software execution.

## 5. Across-seed descriptive summaries

Means and sample standard deviations use the three seed results and `ddof=1`. These summaries are descriptive: all seeds originate from the same dataset source, and the secure Gaussian arm has one OS-backed noise realization per seed-condition.

| Condition | Seed 42 Macro-F1 | Seed 123 Macro-F1 | Seed 2026 Macro-F1 | Macro-F1 mean ± sample SD | BA mean ± sample SD | Accuracy mean ± sample SD | Weighted-F1 mean ± sample SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw_off | 0.126699 | 0.098495 | 0.139938 | 0.121710 ± 0.021167 | 0.225360 ± 0.036897 | 0.151200 ± 0.006053 | 0.092366 ± 0.026269 |
| clip_only | 0.126699 | 0.098495 | 0.139938 | 0.121710 ± 0.021167 | 0.225360 ± 0.036897 | 0.151200 ± 0.006053 | 0.092366 ± 0.026269 |
| eps_0.5 | 0.032430 | 0.063666 | 0.099612 | 0.065236 ± 0.033618 | 0.136389 ± 0.024829 | 0.249400 ± 0.277540 | 0.159122 ± 0.223843 |
| eps_1 | 0.085721 | 0.043317 | 0.041813 | 0.056951 ± 0.024928 | 0.132297 ± 0.048057 | 0.072067 ± 0.054433 | 0.040501 ± 0.023915 |
| eps_2 | 0.031341 | 0.044299 | 0.069284 | 0.048308 ± 0.019287 | 0.153045 ± 0.036193 | 0.078200 ± 0.019079 | 0.025135 ± 0.014958 |
| eps_5 | 0.025557 | 0.044922 | 0.046452 | 0.038977 ± 0.011647 | 0.120849 ± 0.009070 | 0.079600 ± 0.029689 | 0.020148 ± 0.002029 |

## 6. Paired condition differences

Each row computes the left-hand condition minus the matched right-hand condition within seed. The main Gaussian comparisons are against `clip_only`, which controls for the clipping intervention. Epsilon arms are also compared with `raw_off` as requested.

| Contrast | Metric | Seed 42 | Seed 123 | Seed 2026 | Mean ± sample SD |
|---|---|---:|---:|---:|---:|
| clip_only − raw_off | Macro-F1 | +0.000000 | +0.000000 | +0.000000 | +0.000000 ± 0.000000 |
| clip_only − raw_off | Balanced Accuracy | +0.000000 | +0.000000 | +0.000000 | +0.000000 ± 0.000000 |
| eps_0.5 − clip_only | Macro-F1 | -0.094269 | -0.034828 | -0.040326 | -0.056474 ± 0.032846 |
| eps_0.5 − clip_only | Balanced Accuracy | -0.111240 | -0.020429 | -0.135243 | -0.088971 ± 0.060560 |
| eps_1 − clip_only | Macro-F1 | -0.040977 | -0.055177 | -0.098125 | -0.064760 ± 0.029755 |
| eps_1 − clip_only | Balanced Accuracy | -0.045723 | -0.070562 | -0.162903 | -0.093063 ± 0.061745 |
| eps_2 − clip_only | Macro-F1 | -0.095358 | -0.054196 | -0.070654 | -0.073402 ± 0.020718 |
| eps_2 − clip_only | Balanced Accuracy | -0.106688 | -0.046074 | -0.064182 | -0.072314 ± 0.031114 |
| eps_5 − clip_only | Macro-F1 | -0.101142 | -0.053572 | -0.093486 | -0.082733 ± 0.025543 |
| eps_5 − clip_only | Balanced Accuracy | -0.120129 | -0.065449 | -0.127955 | -0.104511 ± 0.034054 |
| eps_0.5 − raw_off | Macro-F1 | -0.094269 | -0.034828 | -0.040326 | -0.056474 ± 0.032846 |
| eps_0.5 − raw_off | Balanced Accuracy | -0.111240 | -0.020429 | -0.135243 | -0.088971 ± 0.060560 |
| eps_1 − raw_off | Macro-F1 | -0.040977 | -0.055177 | -0.098125 | -0.064760 ± 0.029755 |
| eps_1 − raw_off | Balanced Accuracy | -0.045723 | -0.070562 | -0.162903 | -0.093063 ± 0.061745 |
| eps_2 − raw_off | Macro-F1 | -0.095358 | -0.054196 | -0.070654 | -0.073402 ± 0.020718 |
| eps_2 − raw_off | Balanced Accuracy | -0.106688 | -0.046074 | -0.064182 | -0.072314 ± 0.031114 |
| eps_5 − raw_off | Macro-F1 | -0.101142 | -0.053572 | -0.093486 | -0.082733 ± 0.025543 |
| eps_5 − raw_off | Balanced Accuracy | -0.120129 | -0.065449 | -0.127955 | -0.104511 ± 0.034054 |

## 7. Class-level precision, recall and F1

The following values are recomputed from each stored confusion matrix in the fixed order Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware. `NR (no predictions)` means the model emitted no prediction for that class, so precision is undefined; it is distinct from zero precision, which occurs when the class was predicted but no prediction was correct.

| Seed | Condition | Class | Test support | Precision | Recall | F1 |
|---:|---|---|---:|---:|---:|---:|
| 42 | raw_off | Benign | 100 | 0.181818 | 0.020000 | 0.036036 |
| 42 | raw_off | DDoS | 2825 | 0.400000 | 0.012743 | 0.024700 |
| 42 | raw_off | DoS | 501 | 0.134106 | 0.900200 | 0.233437 |
| 42 | raw_off | Mirai | 300 | 0.179661 | 0.176667 | 0.178151 |
| 42 | raw_off | Recon | 453 | 0.299632 | 0.359823 | 0.326981 |
| 42 | raw_off | Spoofing | 200 | 0.431373 | 0.110000 | 0.175299 |
| 42 | raw_off | Web | 433 | 0.294118 | 0.023095 | 0.042827 |
| 42 | raw_off | BruteForce | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | raw_off | Malware | 88 | 0.070261 | 0.488636 | 0.122857 |
| 42 | clip_only | Benign | 100 | 0.181818 | 0.020000 | 0.036036 |
| 42 | clip_only | DDoS | 2825 | 0.400000 | 0.012743 | 0.024700 |
| 42 | clip_only | DoS | 501 | 0.134106 | 0.900200 | 0.233437 |
| 42 | clip_only | Mirai | 300 | 0.179661 | 0.176667 | 0.178151 |
| 42 | clip_only | Recon | 453 | 0.299632 | 0.359823 | 0.326981 |
| 42 | clip_only | Spoofing | 200 | 0.431373 | 0.110000 | 0.175299 |
| 42 | clip_only | Web | 433 | 0.294118 | 0.023095 | 0.042827 |
| 42 | clip_only | BruteForce | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | clip_only | Malware | 88 | 0.070261 | 0.488636 | 0.122857 |
| 42 | eps_0.5 | Benign | 100 | 0.285714 | 0.180000 | 0.220859 |
| 42 | eps_0.5 | DDoS | 2825 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_0.5 | DoS | 501 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_0.5 | Mirai | 300 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_0.5 | Recon | 453 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_0.5 | Spoofing | 200 | 0.036947 | 0.910000 | 0.071011 |
| 42 | eps_0.5 | Web | 433 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_0.5 | BruteForce | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_0.5 | Malware | 88 | 0.000000 | 0.000000 | 0.000000 |
| 42 | eps_1 | Benign | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_1 | DDoS | 2825 | 0.530612 | 0.009204 | 0.018093 |
| 42 | eps_1 | DoS | 501 | 0.119518 | 0.990020 | 0.213287 |
| 42 | eps_1 | Mirai | 300 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_1 | Recon | 453 | 0.337349 | 0.185430 | 0.239316 |
| 42 | eps_1 | Spoofing | 200 | 0.242718 | 0.125000 | 0.165017 |
| 42 | eps_1 | Web | 433 | 0.000000 | 0.000000 | 0.000000 |
| 42 | eps_1 | BruteForce | 100 | 0.083146 | 0.370000 | 0.135780 |
| 42 | eps_1 | Malware | 88 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_2 | Benign | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_2 | DDoS | 2825 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_2 | DoS | 501 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_2 | Mirai | 300 | 0.062565 | 1.000000 | 0.117763 |
| 42 | eps_2 | Recon | 453 | 0.230769 | 0.046358 | 0.077206 |
| 42 | eps_2 | Spoofing | 200 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_2 | Web | 433 | 0.222222 | 0.004619 | 0.009050 |
| 42 | eps_2 | BruteForce | 100 | 0.076190 | 0.080000 | 0.078049 |
| 42 | eps_2 | Malware | 88 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_5 | Benign | 100 | 0.333333 | 0.010000 | 0.019417 |
| 42 | eps_5 | DDoS | 2825 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_5 | DoS | 501 | 0.117689 | 1.000000 | 0.210593 |
| 42 | eps_5 | Mirai | 300 | 0.000000 | 0.000000 | 0.000000 |
| 42 | eps_5 | Recon | 453 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_5 | Spoofing | 200 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_5 | Web | 433 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_5 | BruteForce | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 42 | eps_5 | Malware | 88 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | raw_off | Benign | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | raw_off | DDoS | 2825 | 0.142857 | 0.000708 | 0.001409 |
| 123 | raw_off | DoS | 501 | 0.116063 | 0.998004 | 0.207943 |
| 123 | raw_off | Mirai | 300 | 0.000000 | 0.000000 | 0.000000 |
| 123 | raw_off | Recon | 453 | 0.000000 | 0.000000 | 0.000000 |
| 123 | raw_off | Spoofing | 200 | 0.256757 | 0.285000 | 0.270142 |
| 123 | raw_off | Web | 433 | 0.412214 | 0.374134 | 0.392252 |
| 123 | raw_off | BruteForce | 100 | 0.000000 | 0.000000 | 0.000000 |
| 123 | raw_off | Malware | 88 | 0.020833 | 0.011364 | 0.014706 |
| 123 | clip_only | Benign | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | clip_only | DDoS | 2825 | 0.142857 | 0.000708 | 0.001409 |
| 123 | clip_only | DoS | 501 | 0.116063 | 0.998004 | 0.207943 |
| 123 | clip_only | Mirai | 300 | 0.000000 | 0.000000 | 0.000000 |
| 123 | clip_only | Recon | 453 | 0.000000 | 0.000000 | 0.000000 |
| 123 | clip_only | Spoofing | 200 | 0.256757 | 0.285000 | 0.270142 |
| 123 | clip_only | Web | 433 | 0.412214 | 0.374134 | 0.392252 |
| 123 | clip_only | BruteForce | 100 | 0.000000 | 0.000000 | 0.000000 |
| 123 | clip_only | Malware | 88 | 0.020833 | 0.011364 | 0.014706 |
| 123 | eps_0.5 | Benign | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_0.5 | DDoS | 2825 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_0.5 | DoS | 501 | 0.117171 | 0.982036 | 0.209362 |
| 123 | eps_0.5 | Mirai | 300 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_0.5 | Recon | 453 | 0.284644 | 0.503311 | 0.363636 |
| 123 | eps_0.5 | Spoofing | 200 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_0.5 | Web | 433 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_0.5 | BruteForce | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_0.5 | Malware | 88 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_1 | Benign | 100 | 0.000553 | 0.020000 | 0.001076 |
| 123 | eps_1 | DDoS | 2825 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_1 | DoS | 501 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_1 | Mirai | 300 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_1 | Recon | 453 | 0.135417 | 0.028698 | 0.047359 |
| 123 | eps_1 | Spoofing | 200 | 0.141026 | 0.440000 | 0.213592 |
| 123 | eps_1 | Web | 433 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_1 | BruteForce | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_1 | Malware | 88 | 0.072398 | 0.545455 | 0.127830 |
| 123 | eps_2 | Benign | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_2 | DDoS | 2825 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_2 | DoS | 501 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_2 | Mirai | 300 | 0.063004 | 0.990000 | 0.118468 |
| 123 | eps_2 | Recon | 453 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_2 | Spoofing | 200 | 0.225610 | 0.185000 | 0.203297 |
| 123 | eps_2 | Web | 433 | 0.000000 | 0.000000 | 0.000000 |
| 123 | eps_2 | BruteForce | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_2 | Malware | 88 | 0.074468 | 0.079545 | 0.076923 |
| 123 | eps_5 | Benign | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_5 | DDoS | 2825 | 0.500000 | 0.002124 | 0.004230 |
| 123 | eps_5 | DoS | 501 | 0.000000 | 0.000000 | 0.000000 |
| 123 | eps_5 | Mirai | 300 | 0.007752 | 0.003333 | 0.004662 |
| 123 | eps_5 | Recon | 453 | 0.025641 | 0.209713 | 0.045695 |
| 123 | eps_5 | Spoofing | 200 | 0.134354 | 0.395000 | 0.200508 |
| 123 | eps_5 | Web | 433 | NR (no predictions) | 0.000000 | 0.000000 |
| 123 | eps_5 | BruteForce | 100 | 0.088679 | 0.470000 | 0.149206 |
| 123 | eps_5 | Malware | 88 | 0.000000 | 0.000000 | 0.000000 |
| 2026 | raw_off | Benign | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | raw_off | DDoS | 2825 | 0.765217 | 0.031150 | 0.059864 |
| 2026 | raw_off | DoS | 501 | 0.428571 | 0.209581 | 0.281501 |
| 2026 | raw_off | Mirai | 300 | 0.088535 | 0.983333 | 0.162445 |
| 2026 | raw_off | Recon | 453 | 0.246575 | 0.039735 | 0.068441 |
| 2026 | raw_off | Spoofing | 200 | 0.283582 | 0.095000 | 0.142322 |
| 2026 | raw_off | Web | 433 | 0.322470 | 0.434180 | 0.370079 |
| 2026 | raw_off | BruteForce | 100 | 0.091711 | 0.520000 | 0.155922 |
| 2026 | raw_off | Malware | 88 | 0.055556 | 0.011364 | 0.018868 |
| 2026 | clip_only | Benign | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | clip_only | DDoS | 2825 | 0.765217 | 0.031150 | 0.059864 |
| 2026 | clip_only | DoS | 501 | 0.428571 | 0.209581 | 0.281501 |
| 2026 | clip_only | Mirai | 300 | 0.088535 | 0.983333 | 0.162445 |
| 2026 | clip_only | Recon | 453 | 0.246575 | 0.039735 | 0.068441 |
| 2026 | clip_only | Spoofing | 200 | 0.283582 | 0.095000 | 0.142322 |
| 2026 | clip_only | Web | 433 | 0.322470 | 0.434180 | 0.370079 |
| 2026 | clip_only | BruteForce | 100 | 0.091711 | 0.520000 | 0.155922 |
| 2026 | clip_only | Malware | 88 | 0.055556 | 0.011364 | 0.018868 |
| 2026 | eps_0.5 | Benign | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_0.5 | DDoS | 2825 | 0.571808 | 0.990796 | 0.725130 |
| 2026 | eps_0.5 | DoS | 501 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_0.5 | Mirai | 300 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_0.5 | Recon | 453 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_0.5 | Spoofing | 200 | 0.295775 | 0.105000 | 0.154982 |
| 2026 | eps_0.5 | Web | 433 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_0.5 | BruteForce | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_0.5 | Malware | 88 | 0.029412 | 0.011364 | 0.016393 |
| 2026 | eps_1 | Benign | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_1 | DDoS | 2825 | 0.465753 | 0.012035 | 0.023464 |
| 2026 | eps_1 | DoS | 501 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_1 | Mirai | 300 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_1 | Recon | 453 | 0.281776 | 0.406181 | 0.332731 |
| 2026 | eps_1 | Spoofing | 200 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_1 | Web | 433 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_1 | BruteForce | 100 | 0.010295 | 0.440000 | 0.020119 |
| 2026 | eps_1 | Malware | 88 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_2 | Benign | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_2 | DDoS | 2825 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_2 | DoS | 501 | 0.000000 | 0.000000 | 0.000000 |
| 2026 | eps_2 | Mirai | 300 | 0.074687 | 0.993333 | 0.138928 |
| 2026 | eps_2 | Recon | 453 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_2 | Spoofing | 200 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_2 | Web | 433 | 0.350211 | 0.383372 | 0.366042 |
| 2026 | eps_2 | BruteForce | 100 | 0.070611 | 0.370000 | 0.118590 |
| 2026 | eps_2 | Malware | 88 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_5 | Benign | 100 | 0.311475 | 0.190000 | 0.236025 |
| 2026 | eps_5 | DDoS | 2825 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_5 | DoS | 501 | 0.000000 | 0.000000 | 0.000000 |
| 2026 | eps_5 | Mirai | 300 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_5 | Recon | 453 | 0.089434 | 0.973510 | 0.163819 |
| 2026 | eps_5 | Spoofing | 200 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_5 | Web | 433 | 0.666667 | 0.009238 | 0.018223 |
| 2026 | eps_5 | BruteForce | 100 | NR (no predictions) | 0.000000 | 0.000000 |
| 2026 | eps_5 | Malware | 88 | NR (no predictions) | 0.000000 | 0.000000 |

## 8. Confusion behavior and correction to the ε=0.5 pilot report

The per-run confusion matrices remain in the corresponding `results.json` files. The table summarizes predicted-class counts and the largest off-diagonal confusion for each run. This highlights class collapse without merging different conditions into one ranking.

| Seed | Condition | Predicted-class counts (nonzero only) | Largest off-diagonal cell |
|---:|---|---|---|
| 42 | raw_off | Benign=11, DDoS=90, DoS=3363, Mirai=295, Recon=544, Spoofing=51, Web=34, Malware=612 | 2651: DDoS → DoS |
| 42 | clip_only | Benign=11, DDoS=90, DoS=3363, Mirai=295, Recon=544, Spoofing=51, Web=34, Malware=612 | 2651: DDoS → DoS |
| 42 | eps_0.5 | Benign=63, Spoofing=4926, Malware=11 | 2825: DDoS → Spoofing |
| 42 | eps_1 | DDoS=49, DoS=4150, Recon=249, Spoofing=103, Web=4, BruteForce=445 | 2794: DDoS → DoS |
| 42 | eps_2 | Mirai=4795, Recon=91, Web=9, BruteForce=105 | 2823: DDoS → Mirai |
| 42 | eps_5 | Benign=3, DoS=4257, Mirai=740 | 2822: DDoS → DoS |
| 123 | raw_off | DDoS=14, DoS=4308, Mirai=3, Recon=5, Spoofing=222, Web=393, BruteForce=7, Malware=48 | 2811: DDoS → DoS |
| 123 | clip_only | DDoS=14, DoS=4308, Mirai=3, Recon=5, Spoofing=222, Web=393, BruteForce=7, Malware=48 | 2811: DDoS → DoS |
| 123 | eps_0.5 | DoS=4199, Recon=801 | 2782: DDoS → DoS |
| 123 | eps_1 | Benign=3617, Recon=96, Spoofing=624, Malware=663 | 2747: DDoS → Benign |
| 123 | eps_2 | Mirai=4714, Spoofing=164, Web=28, Malware=94 | 2808: DDoS → Mirai |
| 123 | eps_5 | DDoS=12, DoS=32, Mirai=129, Recon=3705, Spoofing=588, BruteForce=530, Malware=4 | 2793: DDoS → Recon |
| 2026 | raw_off | DDoS=115, DoS=245, Mirai=3332, Recon=73, Spoofing=67, Web=583, BruteForce=567, Malware=18 | 2587: DDoS → Mirai |
| 2026 | clip_only | DDoS=115, DoS=245, Mirai=3332, Recon=73, Spoofing=67, Web=583, BruteForce=567, Malware=18 | 2587: DDoS → Mirai |
| 2026 | eps_0.5 | DDoS=4895, Spoofing=71, Malware=34 | 500: DoS → DDoS |
| 2026 | eps_1 | DDoS=73, Recon=653, BruteForce=4274 | 2789: DDoS → BruteForce |
| 2026 | eps_2 | DoS=12, Mirai=3990, Web=474, BruteForce=524 | 2817: DDoS → Mirai |
| 2026 | eps_5 | Benign=61, DoS=2, Recon=4931, Web=6 | 2825: DDoS → Recon |

**Correction to `E5_CLEAN_SEED42_EPS05_SECURE_GAUSSIAN_PILOT_RESULTS_REPORT.md`:** its prose incorrectly said Malware precision was undefined because there were no Malware predictions. The Seed 42 `eps_0.5` confusion matrix shows predicted counts Benign=63, Spoofing=4,926 and Malware=11 (all other predicted classes=0). None of those 11 Malware predictions was correct. Therefore Malware precision, recall and F1 are all **0**, with test support 88; precision is not undefined. The earlier pilot report was left unchanged; the present report uses the confusion matrix as the source of truth.

Broadly, each noisy condition shows a sharply concentrated prediction distribution, but the dominant predicted class differs by seed and epsilon. The largest errors are often DDoS-to-DoS, DDoS-to-Mirai or DDoS-to-Recon; Seed 42 ε=0.5 instead directs all 2,825 true DDoS records to Spoofing. In the ε=0.5 Seed 2026 run, accuracy is 0.5642 while fixed-nine Macro-F1 is 0.099612 and BA is 0.123018, illustrating why accuracy alone obscures class collapse. Web, BruteForce and Malware recalls are especially unstable/low in the noisy arms, as the full class table shows.

## 9. Interpretation of clipping, noise and epsilon

- **Clipping-only versus raw-off:** Across all three seeds, the reported test Macro-F1 and Balanced Accuracy are identical, and the selected model-state prefixes match within each seed. This is an observed output-level result. The run artifacts deliberately omit private per-client pre-clipping norms and clipping scales, so whether clipping numerically reduced any update is **NOT MEASURED**. Identical reported outputs do not prove that all local updates were below C or that clipping cannot affect another realization.
- **Gaussian perturbation versus clip-only:** For each of the four epsilon settings, all three matched seed differences are negative for both Macro-F1 and BA. The paired mean Macro-F1 differences range from -0.082733 to -0.056474; BA paired means are also negative for every epsilon. This single three-seed comparison is descriptive, not a significance test or a formal privacy–utility law.
- **Epsilon ordering:** Macro-F1 condition means for ε=0.5, 1, 2, 5 are 0.065236, 0.056951, 0.048308, 0.038977; the means descend across this sequence in this observed matrix. Per-seed Macro-F1 does not follow one common ordered pattern, and Balanced Accuracy means are 0.136389, 0.132297, 0.153045, 0.120849, which are non-monotonic. The apparent aggregate Macro-F1 order is not evidence of a causal monotonic relation between epsilon and utility; the noise draw and seed/data realization are not separately identified.
- **Noise-draw variability:** There is one secure OS-backed realization per seed-condition and no repeated independent noise draws with the same data/initialization. Therefore the contribution of secure-noise randomness cannot be separated from seed/sample variation: **NOT IDENTIFIABLE FROM CURRENT DESIGN**.
- **Threshold interpretation:** A target ε is an accounting input for the stated update mechanism and assumptions. It does not certify end-to-end or deployment-level differential privacy. Secure aggregation, DP-SGD, privacy-leakage absence, real distributed isolation and quantum advantage are not established.

## 10. Public artifact and scientific validity checks

All 18 condition directories were checked for result/manifest/checkpoint hash consistency, selected/final state equality, absence of test-based checkpoint selection, and the expected privacy dispatch. JSON/YAML/text outputs and checkpoint context metadata were scanned for raw client updates, noise samples/vectors, RNG seeds/state, per-client update norms, pre-clipping norms, clipping scales and private metadata keys; none were found. The checkpoint model parameters remain restricted. A clean artifact scan does not prove the absence of every privacy leakage channel and is not a DP proof.

The rare-class quota is not natural attack prevalence. Low supports for rare classes limit class-level generalization. Three seeds from one CICIoT2023 source pool do not constitute independent datasets. The observed utility collapse at noisy settings should be reported as-is; it is not a technical execution failure, and no hyperparameters were altered in response to test outcomes.

## 11. Final status and follow-on

**E5 Clean matrix: 18/18 COMPLETED; all per-run technical validations passed.** No run was retried or resumed. The original three Seed 42 pilots remained intact; their recorded checkpoint hashes were rechecked. The E5 result supports a narrow empirical statement about utility under this specified client-update clipping/noise implementation and this particular dataset/protocol. It does not establish end-to-end DP or a general epsilon–utility law.

E6–E9 were not started. Any next experiment should be separately scoped and authorized; no result here changes the frozen protocol or initiates additional training.
