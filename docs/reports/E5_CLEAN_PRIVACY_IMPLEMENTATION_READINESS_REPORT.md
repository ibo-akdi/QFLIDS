# E5 Clean Privacy Implementation Readiness Report

**Date:** 2026-10-29  
**Scope:** Implement and preflight the frozen 18-arm E5 Clean protocol. No model fit, quantum-kernel computation, Nyström landmark generation, or E5 execute command was run.

## Executive status

| Area | Result |
|---|---|
| Frozen protocol/config checks | PASS |
| E1 clean data and preprocessing references | PASS for all three seeds |
| E3 alpha=1 partition references | PASS for all three seeds |
| E5 focused tests | PASS — 75 passed |
| E5 dry-run matrix | PASS — 18/18 passed; no output directories created |
| Full regression suite | PARTIAL — 312 passed, 1 failed, 1 warning |
| Overall implementation readiness | **NOT READY for execute** until the existing full-suite failure is resolved or explicitly dispositioned |

The single full-suite failure is outside the E5 runner: `tests/test_clean_e3_runner.py::test_attempt02_output_is_only_allowlisted_pairing_and_dry_run_creates_nothing` assumes that the E3 alpha=0.1 attempt02 output does not exist, while that output directory currently exists. It was left untouched. The suite was run with a project-local pytest temporary directory; this removed two unrelated Windows temporary-directory rename failures seen in the initial run. The remaining failure was not hidden or modified. The warning was scikit-learn's expected “y_pred contains classes not in y_true” warning in `tests/test_federation_calibration.py`.

## 1. Frozen protocol conformance

The new reference config is `configs/e5_clean_rare_alpha1_reference.yaml` (SHA-256: `e222620276406a5dd8984b45c8e382d7828b19deb33a2d5cb7a32e71ee175e7f`). The runner pins the config path and validates its scientific fields rather than accepting YAML defaults silently.

The implemented allowlist is 3 seeds (`42`, `123`, `2026`) × 6 conditions (`raw_off`, `clip_only`, `eps_0.5`, `eps_1`, `eps_2`, `eps_5`). Every seed-condition pair has one exact output path under `results/clean_revalidation/e5_rare_seed{seed}_alpha1/{condition}/`. Unknown seeds, conditions, config paths, and output paths are rejected. Existing output directories fail closed; there is no resume path.

The validated fixed protocol is CICIoT2023 Rare-Class Clean, 600/1,000/5,000 train/validation/test, 46 source features and 4 train-fitted PCA features; 3 clients with all 3 participating; class-wise Dirichlet α=1; fixed four-qubit fidelity kernel; synthetic landmarks; rank-16 Nyström; kernel subsample cap 64; uniform aggregation; SGD, Crammer–Singer, learning rate 0.20, regularization 0.20, 3 local epochs and at most 5 rounds. The checkpoint rule is validation fixed-9 Macro-F1, then validation Balanced Accuracy, then earlier round. Test is only evaluated after the selected validation state has been persisted and checked.

## 2. Files created and implementation structure

- `src/clean_e5_runner.py` — E5-specific fail-closed preflight and orchestration.
- `scripts/run_clean_e5.py` — CLI wrapper.
- `configs/e5_clean_rare_alpha1_reference.yaml` — frozen reference config.
- `tests/test_clean_e5_runner.py` — focused unit and filesystem tests.
- `E5_CLEAN_PRIVACY_IMPLEMENTATION_READINESS_REPORT.md` — this report.

The E5 orchestrator reuses the existing `FedQKSVMClient`, `FedQKSVMServer`, clean E1/E2 validators, and the E3 alpha=1 partition provenance. It does not modify `src/federation.py`, remove the generic secure-DP/checkpoint guard, or change E1–E3 runner behavior. It uses a direct E5-specific orchestration loop because the general federation entry point intentionally does not support the frozen clipping-only condition and retains security restrictions for secure DP.

## 3. Privacy-condition dispatch

| Condition | Existing client mode | Clipping | Gaussian noise | Target ε/δ in E5 record | Interpretation |
|---|---|---:|---:|---|---|
| `raw_off` | `locality` | off | off | null / null | Unclipped, unnoised utility reference; no privacy claim |
| `clip_only` | `clip` | joint coefficient+bias update, L2 C=1 | off | null / null | Clipping utility ablation; not DP and no privacy budget |
| `eps_0.5` | `dp`, secure RNG | C=1 | analytic Gaussian | 0.5 / 1e-5 | Target client-update accounting input under the frozen assumptions |
| `eps_1` | `dp`, secure RNG | C=1 | analytic Gaussian | 1 / 1e-5 | Same scope |
| `eps_2` | `dp`, secure RNG | C=1 | analytic Gaussian | 2 / 1e-5 | Same scope |
| `eps_5` | `dp`, secure RNG | C=1 | analytic Gaussian | 5 / 1e-5 | Same scope |

`clip_only` calls the existing client's `privacy_mode="clip"` branch; it does not call the Gaussian mechanism or create epsilon/delta accounting. No `DP-SGD` claim is made. The four noisy arms use the existing `privacy_mode="dp"` branch with `dp_randomness_mode="secure"`; the implementation uses `secrets.SystemRandom` and does not seed or persist its state. Unit tests mock the secure mechanism path and check the dispatch without running a noisy model fit.

### Gaussian calibration and accounting targets

Sigma is computed at runtime through the existing analytic Gaussian calibrator with per-round ε=`target ε/5`, per-round δ=`1e-5/5=2e-6`, sensitivity upper bound `2C=2`, five-round basic composition, all 3 clients participating every round, and no sampling amplification. The expected calibration checks passed at absolute tolerance `2e-9`:

| Target ε | Runtime σ |
|---:|---:|
| 0.5 | 69.38892114548885 |
| 1 | 36.41837522360821 |
| 2 | 19.098390933829 |
| 5 | 8.161186431179509 |

These ε values are target accounting inputs for a clipped/noised fixed-client update transcript under the specified assumptions. They are not an end-to-end guarantee for the application. Preprocessing statistics, data locality, client/process isolation, validation and test releases, checkpoint/model release, metadata, and secure aggregation are not established as protected by this mechanism. No secure aggregation is implemented. The system is a single-process software simulation, not a physical distributed network.

## 4. Clean data, E1 preprocessing, and E3 partition provenance

For each seed the preflight recomputes and compares clean artifact fingerprints, manifest/source fingerprints, split overlap, E1 manifest and preprocessing identity, and encoded split identities. It requires 600/1,000/5,000 rows, 46 raw features, 4 encoded features, the fixed nine-class order, and no train/validation/test content overlap. E1 train-only preprocessing is reused as a read-only verified artifact; validation/test are not fitted.

| Seed | E1 preprocessing SHA-256 | E3 α=1 partition SHA-256 | Client sizes | Dry-run arms |
|---:|---|---|---:|---:|
| 42 | `eeb9e61955c470e70157e6cb5c5920f3bbefe00c56da22c2f344e2fc2f4d1644` | `b397a5a0c2159a176cddcb326ba0f2d718702d4cdcc75087c905aa5cea2fc7e3` | 103 / 215 / 282 | 6/6 PASS |
| 123 | `fe9b5ee655c075f4c60dc7c6e3bbceabee59f27de1d7364694483cbeaf14b6d6` | `870f115855f775945af8dc5d6667e40d6401523ae7b6e01b8518a4cf15dda53d` | 162 / 359 / 79 | 6/6 PASS |
| 2026 | `db9ce7b6f2cb06526cd952855a75e8ef986788c800f5bdda4cab63d63bb7136d` | `7747bf960c23e410daa94179d3d22a2194b3b7aeec53752c2d9024b7b1130e88` | 292 / 162 / 146 | 6/6 PASS |

The partition hashes above were regenerated from the clean training labels and compared with the completed E3 alpha=1 manifests; they were not accepted solely from the protocol report. The runner checks that the six E5 arms for one seed share the same partition. E3 classifier checkpoints are not loaded. During a future execute, quantum initialization, synthetic landmarks, Nyström transform, and initial classifier state must reproduce the corresponding E3 shared provenance before training proceeds; dry-run deliberately does not calculate kernels or landmarks.

The config hash is `e222620276406a5dd8984b45c8e382d7828b19deb33a2d5cb7a32e71ee175e7f`. Seed 42 direct CLI dry-run also verified the actual wrapper path and reported zero split overlaps, the E1 preprocessing hash, the E3 partition fingerprint, and `output_created=false`.

## 5. Aggregation, checkpoint, and output safeguards

Each round requires exactly three contributions and verifies weights `[1/3, 1/3, 1/3]`. Neither `fed_sample` nor `fed_class_noise` is used. Each round's validation fixed-9 Macro-F1 and Balanced Accuracy drive the frozen selector; ties resolve to the earlier round. The selected state is stored at an immutable round-specific filename using the existing Windows-safe persistence helper: unique same-directory temporary file, flush/fsync, closed handle before rename, refusal to overwrite, and fail-closed on `PermissionError`.

Before test evaluation, the runner reloads the checkpoint and verifies its context and selected-state fingerprint. It then checks the final test model-state hash equals the selected state. Checkpoint file SHA-256 (full 64 hex) is recorded separately from the model-state fingerprint (12 hex). Provenance includes clean/E1/config/dataset/partition/landmark/Nyström/initial-state hashes. These execution-time checks have not been exercised on a real E5 fit in this task.

Dry-run is read-only: it does not make output or parent directories, fit models, evaluate a kernel, make landmarks, draw Gaussian noise, or write checkpoints. Historical caches/checkpoints are not read. Public JSON and manifest outputs are allow-listed/scanned against client-specific update tensors, private norms/scales, client IDs/counts/supports, RNG seed/state, or noise draws. Only aggregate results, chosen-round information, privacy-condition parameters, communication-byte accounting, timing, and provenance hashes are intended to be persisted. Validation-selection metadata and the model/checkpoint are still data-derived and are explicitly outside any end-to-end DP claim; checkpoint artifacts must not be treated as freely publishable.

## 6. Tests and dry-run matrix

### Focused tests

Command: ` .\.venv-py310\Scripts\python.exe -m pytest tests\test_clean_e5_runner.py -q `  
Result after the final E5 code edits: **75 passed**.

Coverage includes seed/condition/output allowlists, raw and clipping-only dispatch, no epsilon accounting for clipping-only, target epsilon/delta and sigma, secure mode dispatch, basic composition, partition determinism/coverage, uniform weights, fixed-9 metrics, validation tie-breaking, immutable checkpoint SHA-256 and refusal to overwrite, simulated `PermissionError`, sensitive-key scanning, and dry-run non-execution.

### Full regression

Command: ` .\.venv-py310\Scripts\python.exe -m pytest tests -q --basetemp=tests\.pytest-tmp-e5-full `  
Result on the final code: **312 passed, 1 failed, 1 warning** in 59.22 s. The failed test is the unrelated E3 existing-output assumption described above. The warning is the scikit-learn metric warning described above. The initial default-temp run additionally showed two E3 checkpoint tests failing because the sandbox-managed Windows temp path denied `os.rename`; the isolated project-local-temp full run passed those two tests. The E3 test and artifacts were not altered.

### All 18 preflight-only arms

Each row validated clean/E1/E3 provenance, condition dispatch, accounting target, exact output mapping, cache policy, and no-training/no-output flags. All rows passed.

| Seed | `raw_off` | `clip_only` | `eps_0.5` | `eps_1` | `eps_2` | `eps_5` |
|---:|---|---|---|---|---|---|
| 42 | PASS | PASS | PASS (σ 69.3889211455) | PASS (σ 36.4183752236) | PASS (σ 19.0983909338) | PASS (σ 8.1611864312) |
| 123 | PASS | PASS | PASS (σ 69.3889211455) | PASS (σ 36.4183752236) | PASS (σ 19.0983909338) | PASS (σ 8.1611864312) |
| 2026 | PASS | PASS | PASS (σ 69.3889211455) | PASS (σ 36.4183752236) | PASS (σ 19.0983909338) | PASS (σ 8.1611864312) |

All dry-run rows reported `training_started=false` and `output_created=false`. No `results/clean_revalidation/e5_rare_seed*_alpha1/` output directory exists as a result of these checks. The standalone Seed 42 `raw_off` CLI dry-run passed as well.

## 7. Runtime environment

Python environment used: `.venv-py310`, Python 3.10.0, NumPy 2.2.6, scikit-learn 1.7.2, SciPy 1.15.2, PyYAML 6.0.3. No training or quantum-kernel computation was run, so this report does not claim execute-time compatibility of the quantum backend or the full noisy training loop.

## 8. Readiness decision and first pilot command

**E5 protocol preflight: PASS. E5-specific focused tests: PASS. E5 18-arm dry-run: PASS. Overall E5 execute readiness: NOT READY / BLOCKED BY FULL-REGRESSION FAILURE.**

The safe first pilot, once the suite-level issue is resolved or explicitly dispositioned, is Seed 42 `raw_off`. The dry-run printed this exact execute command; **it was not run in this task**:

```powershell
.\.venv-py310\Scripts\python.exe scripts\run_clean_e5.py --config configs\e5_clean_rare_alpha1_reference.yaml --seed 42 --condition raw_off --output results\clean_revalidation\e5_rare_seed42_alpha1\raw_off --execute
```

This pilot would verify the E5 orchestration, uniform aggregation, actual kernel/Nyström provenance, checkpoint persistence, metric consistency, and public-artifact filtering for the non-noisy path. It would **not** exercise clipping or secure Gaussian noise. The four noisy conditions still require a later explicitly authorized execute-phase validation. The three seeds originate from the same CICIoT2023 source pool and are not independent datasets. E5 remains a narrow update-clipping/noise utility study, not an end-to-end DP or secure-aggregation result.

## 9. Final PASS / PARTIAL / FAIL assessment

- **PASS:** frozen config validation; three clean dataset/E1 preprocessing matches; three E3 α=1 partition matches; all 18 condition/output dry-runs; runtime analytic sigma checks; raw/clip/noisy dispatch unit coverage; secure RNG dispatch unit coverage; immutable checkpoint and fail-closed unit coverage; sensitive-key filtering unit coverage; E5 focused tests (75/75); standalone raw-off CLI dry-run.
- **PARTIAL:** full project regression (312 passed, 1 unrelated existing E3 test failed, 1 sklearn warning); actual model/map/checkpoint execution was intentionally not performed; secure Gaussian sampling was mocked in tests and not exercised in a real training run.
- **FAIL:** none within the E5 focused tests or the 18 E5 preflight conditions. The full suite is not all-green because of the unrelated existing-output E3 test.
- **NOT READY:** overall execute gate remains closed until the full regression failure is dispositioned. No actual E5 training was started.
