# E5 Clean Seed 42 Clip-Only Pilot Results

## 1. Execution status

**COMPLETED.** The single requested E5 condition, Seed 42 `clip_only`, completed at `2026-10-29T19:58:07.960848+00:00`. The run selected round 5; no retry, resume, or other E5 condition was run. The execute command was the specified frozen-config command. The raw-off run was read-only throughout.

## 2. Frozen protocol and data validation

The run used CICIoT2023 Rare-Class Clean with 600/1,000/5,000 train/validation/test rows, 3/3 clients, class-wise Dirichlet α=1.0, uniform aggregation, fixed four-qubit fidelity kernel, synthetic landmarks, Nyström rank 16, kernel subsample 64, SGD, Crammer–Singer, learning rate 0.20, regularization 0.20, 3 local epochs and at most 5 rounds. The frozen config SHA-256 was `e222620276406a5dd8984b45c8e382d7828b19deb33a2d5cb7a32e71ee175e7f`. The clean manifest SHA-256 was `974ea39c0640e9700eb15677a4fee2625258ff5231ee4fb7e5b47ef5c129db0f`; E1 preprocessing SHA-256 was `eeb9e61955c470e70157e6cb5c5920f3bbefe00c56da22c2f344e2fc2f4d1644`. The clean-data validation found no split overlap (train–validation, train–test and validation–test all zero). No legacy cache was used.

The alpha=1 partition fingerprint was `b397a5a0c2159a176cddcb326ba0f2d718702d4cdcc75087c905aa5cea2fc7e3` with client sizes **103 / 215 / 282**. The three-client full-participation and fixed class ordering were retained.

## 3. Matched provenance against raw-off

The raw-off and clip-only runs match on clean manifest and NPZ fingerprints, source fingerprints, E1 manifest/preprocessor/encoded fingerprints, E3 alpha=1 manifest and partition fingerprint. Their result provenance also matches on dataset fingerprint (`d814820f2c10c6aff21abe3cd8f375e204597ad72c06d6b1b58f6c166675d864`), landmark fingerprint (`1d85d5f96f74829a187826efacf11e5d250c7cab3cee78b3ad70e4e2db1e017a`), Nyström transformation fingerprint (`95224be3d07dff32a14fbee2286f08f976645112043bc01657b8c1f0ebcb9dd3`), initial classifier-state hash (`3fdab9c0e489`), effective rank (16), uniform aggregation and three clients per round. The same config SHA and optimizer/round settings were used. The intended condition-level intervention was clipping dispatch.

All five rounds record aggregation weights `[1/3, 1/3, 1/3]` and effective Nyström rank 16. No `fed_sample` or `fed_class_noise` aggregation was used.

## 4. Clipping mechanism and privacy scope

The run manifest records `dispatch=clip`, clipping enabled, L2 clipping bound **C=1.0**, Gaussian noise disabled, target ε and δ null, sigma null, privacy accounting null, and RNG mode null. The source implementation in `src/federation.py` (`clip_joint_client_model_delta`, called from `FedQKSVMClient.local_round` for `privacy_mode="clip"`) concatenates coefficient and bias deltas, computes their joint L2 norm, and applies the scale `min(1, C / ||u||₂)`. Thus the clipping mechanism was dispatched. A norm at or below C is unchanged; activation of the code path does not imply an update was actually reduced.

**Whether any client update exceeded C and was numerically reduced: NOT MEASURED.** Per-client pre-clipping norms are private diagnostics and are not in the allowed persisted outputs; this run did not add or expose them. The identical 12-character selected/final state hashes and identical reported metrics do not establish that every update was below C, nor prove that clipping had no effect at intermediate steps.

This is a clipping-only utility condition, **not Differential Privacy**. It has no Gaussian noise, ε/δ accounting, formal DP guarantee, secure aggregation or end-to-end privacy guarantee.

## 5. Validation checkpoint and provenance

Checkpoint selection followed validation fixed-9 Macro-F1, then validation Balanced Accuracy, then earlier round. Round 5 was selected (validation Macro-F1 0.132951989; validation Balanced Accuracy 0.234362005). Test data were not used for selection. The immutable checkpoint is `selected_validation_checkpoint_round_05.pkl`; its full file SHA-256 `28eb41f15d9ce533ae2a36dbb458b4c8178b9a73324fb2966ce0accdff0ec9b5` matches both result and run manifest. The selected and final-test model-state hash is `cb941ac00333` (12-character SHA-256 prefix); the two recorded state hashes match. The checkpoint is a model artifact and should not be treated as an openly publishable artifact under a DP claim.

## 6. Test metrics and recomputation

The confusion matrix was used to independently recompute the aggregate metrics. The recomputed values match `results.json`:

| Metric | Clip-only | Raw-off | Clip-only − raw-off |
|---|---:|---:|---:|
| Accuracy | 0.156000 | 0.156000 | +0.000000 |
| Balanced Accuracy | 0.232352 | 0.232352 | +0.000000 |
| Fixed-9 Macro-F1 | 0.126699 | 0.126699 | +0.000000 |
| Weighted-F1 | 0.091263 | 0.091263 | +0.000000 |

| Class | Test support | Precision | Recall | F1 | Raw-off recall | Recall difference |
|---|---:|---:|---:|---:|---:|---:|
| Benign | 100 | 0.181818 | 0.020000 | 0.036036 | 0.020000 | +0.000000 |
| DDoS | 2825 | 0.400000 | 0.012743 | 0.024700 | 0.012743 | +0.000000 |
| DoS | 501 | 0.134106 | 0.900200 | 0.233437 | 0.900200 | +0.000000 |
| Mirai | 300 | 0.179661 | 0.176667 | 0.178151 | 0.176667 | +0.000000 |
| Recon | 453 | 0.299632 | 0.359823 | 0.326981 | 0.359823 | +0.000000 |
| Spoofing | 200 | 0.431373 | 0.110000 | 0.175299 | 0.110000 | +0.000000 |
| Web | 433 | 0.294118 | 0.023095 | 0.042827 | 0.023095 | +0.000000 |
| BruteForce | 100 | NR | 0.000000 | 0.000000 | 0.000000 | +0.000000 |
| Malware | 88 | 0.070261 | 0.488636 | 0.122857 | 0.488636 | +0.000000 |

The two runs produced identical reported test metrics and class recalls in this single seed and protocol. This is a descriptive observation, not evidence of equivalence or a general clipping effect. BruteForce precision is undefined because the model made no BruteForce predictions; recall and F1 are zero at support 100.

### Confusion matrix (rows: true class; columns: predicted class)

| True \ Predicted | Benign | DDoS | DoS | Mirai | Recon | Spoofing | Web | BruteForce | Malware |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benign | 2 | 9 | 0 | 3 | 44 | 12 | 2 | 0 | 28 |
| DDoS | 0 | 36 | 2651 | 125 | 1 | 0 | 0 | 0 | 12 |
| DoS | 0 | 6 | 451 | 44 | 0 | 0 | 0 | 0 | 0 |
| Mirai | 0 | 2 | 240 | 53 | 0 | 0 | 0 | 0 | 5 |
| Recon | 3 | 19 | 21 | 60 | 163 | 5 | 11 | 0 | 171 |
| Spoofing | 3 | 15 | 0 | 6 | 68 | 22 | 2 | 0 | 84 |
| Web | 3 | 3 | 0 | 2 | 181 | 12 | 10 | 0 | 222 |
| BruteForce | 0 | 0 | 0 | 2 | 44 | 0 | 7 | 0 | 47 |
| Malware | 0 | 0 | 0 | 0 | 43 | 0 | 2 | 0 | 43 |

Class order: Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware.

## 7. Round metrics, runtime and communication accounting

| Round | Validation fixed-9 Macro-F1 | Validation BA | Aggregation weights | Effective rank |
|---:|---:|---:|---|---:|
| 1 | 0.097131195 | 0.215784082 | [1/3, 1/3, 1/3] | 16 |
| 2 | 0.117663987 | 0.227679275 | [1/3, 1/3, 1/3] | 16 |
| 3 | 0.120753227 | 0.231216109 | [1/3, 1/3, 1/3] | 16 |
| 4 | 0.123718398 | 0.229823648 | [1/3, 1/3, 1/3] | 16 |
| 5 | 0.132951989 | 0.234362005 | [1/3, 1/3, 1/3] | 16 |

End-to-end runtime was **32.673 s** (training-round sum 7.934 s). Serialized in-process communication accounting was **38621 upload bytes + 61815 download bytes = 100436 bytes**. This is not a physical network measurement.

## 8. Artifact safety and integrity

The results and run-manifest SHA-256 values were checked against their recorded values. The checkpoint file SHA-256 was checked independently. The run records `client_private_diagnostics_persisted=false`. The generated JSON/YAML public-facing files were checked for raw update tensors, noise vectors/seeds/state, pre-clipping norm fields and private metadata keys; none were found. The checkpoint itself contains model state and remains a restricted artifact; this check does not establish end-to-end privacy.

## 9. Scientific interpretation and limitations

The run demonstrates that the frozen clean E5 orchestration completed with clipping dispatch enabled and its provenance/checkpoint checks intact. Its metrics exactly match the raw-off reference in this one Seed 42 run, yielding Δ Macro-F1 **+0.000000** and Δ Balanced Accuracy **+0.000000**. Since per-update clipping scales were intentionally not persisted, the evidence cannot establish whether any update was reduced. One seed, one clean sample realization and a low-support rare-class test set do not support generalization or a causal performance claim. No Gaussian-noise condition was run.

## 10. Next secure Gaussian pilot readiness

**NOT YET VERIFIED BY THIS RUN.** This clip-only execution verifies neither secure Gaussian sampling during training nor noisy-update integration. No ε condition was run. A later, separately authorized Gaussian pilot must independently verify its secure RNG/noise path, accounting metadata, state/checkpoint provenance and output privacy controls before any utility result is interpreted. No further condition was started here.
