# E5 Clean Privacy Regression Gate Report

**Date:** 2026-10-29  
**Scope:** Correct the stale E3 output-state test assumption and revalidate E5 readiness. No E5 or other model training was run.

## Executive result

| Gate | Result |
|---|---|
| Root cause of former failure | Confirmed stale test assumption; production output protection was correct |
| Test-only change | PASS — isolated temporary project root, both absent and existing output cases tested |
| Production code changes | None |
| Completed E3 Attempt02 archive | Preserved; manifest and results hashes unchanged |
| E3 focused tests | PASS — 17 passed |
| E5 focused tests | PASS — 75 passed |
| Full regression | PASS — 313 passed, 1 warning, 0 failed |
| E5 dry-run matrix | PASS — 18/18 |
| E5 first-pilot readiness | **READY FOR FIRST PILOT** (execution preparation only) |

## 1. Former E3 test failure and root cause

The failing test was `tests/test_clean_e3_runner.py::test_attempt02_output_is_only_allowlisted_pairing_and_dry_run_creates_nothing`. Its first assertion required `PROJECT_ROOT / results/clean_revalidation/e3_rare_seed2026_alpha0.1_attempt02` not to exist. That assumption became false after the E3 Attempt02 experiment completed and its result directory was populated.

The runner's behavior is correct: `_load_request` first verifies the exact allowlisted seed/alpha/output pairing and that the output is inside `results/clean_revalidation`, then rejects an existing output with `PreflightError("Output already exists; refusing overwrite/resume")`. The old test failed before invoking that production check. The failure was caused by a test coupled to mutable real-project filesystem state, not by a runner defect.

The isolated, pre-fix test was run by itself and reproduced the failure (`1 failed`), confirming the cause.

## 2. Minimum test correction

Only `tests/test_clean_e3_runner.py` was changed among the code/test files. The former test now constructs an isolated temporary project root, copies the pinned E3 config there, supplies small mocked clean/E1 validation metadata, and keeps the real E3 output allowlist, `_load_request` output-existence checks, dry-run CLI path, and fail-closed execute dispatch active.

It tests two distinct states:

1. **Output absent:** the allowed Attempt02 output does not exist. The real dry-run CLI returns a valid preflight summary with training and kernel/landmark work disabled; it creates no output directory.
2. **Output present:** the isolated allowed output contains a sentinel manifest. An execute request is rejected during preflight, `execute_run` is not called, and the sentinel remains byte-for-byte unchanged. This verifies no overwrite and no resume.

The test also calls the real validator against the completed production Attempt02 output and verifies it fails closed. SHA-256 hashes of its `run_manifest.json` and `results.json` are compared before and after the check and remain unchanged. The E3 experiment directory is not used as a pytest temporary directory and is never written to by this task.

No `skip`, `xfail`, unconditional pass, or global `Path.exists()` monkeypatch was added. No production code was changed.

## 3. Files changed

- `tests/test_clean_e3_runner.py` — replaced the stale real-filesystem absence assertion with isolated tests for absent and existing output states.
- `E5_CLEAN_PRIVACY_REGRESSION_GATE_REPORT.md` — this requested report.

Unchanged: `src/federation.py`, `src/clean_e3_runner.py`, `src/clean_e5_runner.py`, E5 config/protocol, all E1/E2/E3 results, the Attempt02 archive, and the paper.

## 4. Test results

### Repaired regression test, run alone

```text
1 passed in 8.12s
```

### E3 focused tests

Command: ` .\.venv-py310\Scripts\python.exe -m pytest tests\test_clean_e3_runner.py -q --basetemp=tests\.pytest-tmp-e3-focused-final `

```text
17 passed in 10.16s
```

### E5 focused tests

Command: ` .\.venv-py310\Scripts\python.exe -m pytest tests\test_clean_e5_runner.py -q --basetemp=tests\.pytest-tmp-e5-focused-final `

```text
75 passed in 10.07s
```

The E5 coverage still includes raw-off and clip-only dispatch, no Gaussian call/accounting in clipping-only mode, secure RNG dispatch for noisy arms, runtime analytic sigma calibration, uniform aggregation, data and partition provenance, immutable checkpoint persistence, selected/final state hash checks, sensitive metadata filtering, output isolation, and non-executing dry-run behavior.

### Full regression

Command, as requested:

```powershell
.\.venv-py310\Scripts\python.exe -m pytest tests -q --basetemp=tests\.pytest-tmp-e5-regression-final
```

Result:

```text
313 passed, 1 warning in 57.12s
```

The sole warning is from `tests/test_federation_calibration.py::test_multiclass_metrics_include_predicted_only_classes_and_fixed_label_fpr`: scikit-learn warns that `y_pred` contains classes absent from `y_true`. It is a metric edge-case warning, not a test failure.

The requested pytest temporary root already existed from the immediately preceding isolated single-test run. Its contents were inspected and consisted only of that test's temporary fixture files; the full-suite invocation reused that test-only directory. No scientific result directory was used as pytest temporary storage.

## 5. E5 frozen protocol and dry-run revalidation

The frozen config and its SHA-256 are unchanged (`e222620276406a5dd8984b45c8e382d7828b19deb33a2d5cb7a32e71ee175e7f`). E5 remains 3 seeds × 6 conditions with the frozen clean data, E1 train-fitted preprocessing, E3 alpha=1 partition, uniform aggregation, fixed quantum kernel/Nyström settings, and validation-only checkpoint selection. No protocol/accounting changes were made.

The full E5 clean dry-run matrix was repeated after the regression suite:

| Seed | `raw_off` | `clip_only` | `eps_0.5` | `eps_1` | `eps_2` | `eps_5` |
|---:|---|---|---|---|---|---|
| 42 | PASS | PASS | PASS | PASS | PASS | PASS |
| 123 | PASS | PASS | PASS | PASS | PASS | PASS |
| 2026 | PASS | PASS | PASS | PASS | PASS | PASS |

**Total: 18 PASS, 0 PARTIAL, 0 FAIL.** For every condition, training was not started, the quantum kernel was not computed, landmarks were not generated, and the output directory was not created. Clean artifact hashes, E1 preprocessing identity, E3 partition identity, config/condition routing, Gaussian accounting targets, and output isolation passed their preflight checks.

## 6. PASS / PARTIAL / FAIL and readiness

- **PASS:** repaired E3 output-state test; 17 E3 tests; 75 E5 tests; full regression (313 passed); 18/18 E5 dry-runs; E3 Attempt02 archive integrity check; frozen E5 protocol unchanged.
- **PARTIAL:** the secure Gaussian and clipping-only paths have unit/mock coverage but have not yet been validated in actual E5 training. This is an execution-stage limitation, not a preflight failure.
- **FAIL:** none.

### Decision

**E5 CLEAN IMPLEMENTATION — READY FOR FIRST PILOT.** This means the preparation, test, and dry-run gates pass. It does not mean E5 has been experimentally executed, nor does it establish an end-to-end differential-privacy guarantee. The secure Gaussian and clipping-only conditions require their own later real-training validation.

## 7. First pilot command — verified, not run

The Seed 42 `raw_off` command remains the first pilot. Its arguments match the validated config and allowlisted output path. **This command was not executed.**

```powershell
.\.venv-py310\Scripts\python.exe scripts\run_clean_e5.py --config configs\e5_clean_rare_alpha1_reference.yaml --seed 42 --condition raw_off --output results\clean_revalidation\e5_rare_seed42_alpha1\raw_off --execute
```

This pilot would validate real-training orchestration, uniform aggregation, kernel/Nyström provenance, checkpoint persistence, and result-artifact handling for the unnoised path. It would not validate clipping-only or secure Gaussian behavior in a real training run.
