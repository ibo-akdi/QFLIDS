# E1 Natural Clean Runner Readiness Report

**Karar: READY for the explicitly requested Natural seed-42 E1 run, subject to separate authorization to execute. No model training was started in this task.**

## 1. Scope and changes

The E1 runner was extended to accept only the two explicitly allowlisted clean configurations: `configs/academic_rare_class_clean.yaml` and `configs/academic_natural_clean.yaml`. The selected config, its declared protocol, the clean manifest, and the embedded NPZ manifests must agree. Artifact resolution now uses the protocol-specific directory (`rare_class/seed_N` or `natural_prior/seed_N`). The Rare-Class seed-42 support assertion remains restricted to that protocol; Natural supports are read from and checked against the Natural artifacts and their manifest.

Changed files:

- `src/clean_e1_runner.py` — allowlisted protocol-aware config/artifact validation, protocol-specific manifests and experiment names, metric policy metadata, and per-class reporting for unsupported classes.
- `src/metrics.py` — optional explicit label set for macro metrics; records fixed/observed Macro-F1 and Balanced Accuracy class scopes. Existing callers retain the former observed-label behavior unless they pass the new argument. Zero-support Recall is null; F1 is null when the class is neither present nor predicted, and zero when unsupported-class false-positive predictions occur.
- `src/baselines.py` — optional macro-F1 label set passed through to the shared metric evaluator; existing callers are unchanged by default.
- `tests/test_clean_e1_runner.py` — protocol allowlist, Natural artifact path/protocol/support checks, fixed-label metric semantics, and validation-ranking behavior for the Natural six-class support case.

No YAML, clean data artifact, historical result, paper, or old cache was modified. The existing 11-model list and E1 settings remain in place. Scaler/PCA fitting, kernel computation, and model training code paths were not invoked during dry-run.

## 2. Natural configuration and artifact verification

The actual preflight used `configs/academic_natural_clean.yaml`, seed 42, and output target `results/clean_revalidation/e1_natural_seed42/`. Its SHA-256 was `582fc9092480553af1cfc9daa097953fb121189e8ca829f87b09a6836ebca1f3`.

The runner verified all three clean NPZ artifacts under `results/clean_data_validation/natural_prior/seed_42/`, their embedded manifests and sample fingerprints, source CSV fingerprints, feature schema, class supports, and pairwise split disjointness. Verified dimensions were train 600×46, validation 1,000×46, and test 5,000×46. Pairwise content overlap was zero. Source CSV SHA-256 values matched the clean manifest (train `ede08dc57e57369fcf35a2b1ea81b81bad0a9a2ad91bc08eceb646bd89117b04`; validation `b13775e87ef64c8dd66c910d4585323f99b1209f2508c75a0a0a8d584caf20d8`; test `15aeb1f47a7bd3e3fc394d18d7b196b3640329abaae65d5220df4def6119bfc6`). Artifact fingerprints were also included in the dry-run JSON output.

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Benign | 14 | 23 | 118 |
| DDoS | 438 | 729 | 3,637 |
| DoS | 104 | 173 | 868 |
| Mirai | 34 | 56 | 284 |
| Recon | 4 | 8 | 37 |
| Spoofing | 6 | 11 | 52 |
| Web | 0 | 0 | 3 |
| BruteForce | 0 | 0 | 1 |
| Malware | 0 | 0 | 0 |
| **Total** | **600** | **1,000** | **5,000** |

The Natural protocol therefore cannot learn Web, BruteForce, or Malware from these training data. Web and BruteForce test support is too small for reliable class-level generalization claims; Malware has no test support and its test Recall/F1 is not estimable. The data were not rebalanced or supplemented.

## 3. Metric and selection semantics

Clean E1 now uses a fixed nine-class label universe and `zero_division=0` for its primary Macro-F1, including during the QKSVM and PCA4 RBF-SVM validation grid. The observed-class Macro-F1 is recorded separately as a diagnostic. With Natural seed-42 validation, only six classes have true support and the classifiers trained without the other three cannot predict those absent training classes; in that specific case, fixed-nine Macro-F1 is the six-class observed Macro-F1 multiplied by 6/9, so the ordering of grid candidates is unchanged. A synthetic regression test checks this relation; it is not a model experiment.

Balanced Accuracy follows scikit-learn's supported-class behavior: it averages Recall over classes with positive true support in that split. The run records the corresponding class scope. Thus validation Balanced Accuracy covers six supported classes and test Balanced Accuracy covers the eight classes with nonzero test support. The fixed-nine Macro-F1 and supported-class Balanced Accuracy have different explicit denominators. Per-class Recall/F1 for a class with zero true support are marked not estimable; a predicted-only unsupported class receives F1=0 to reflect its false-positive predictions.

The 11-model comparison remains: Logistic Regression, RBF-SVM, Random Forest, LightGBM, XGBoost, the corresponding five PCA4 classical models, and centralized QKSVM. Raw/PCA classical models and QKSVM final metrics receive the fixed nine-label macro definition. Validation selection remains limited to the existing C/class-weight grid and does not access test labels.

## 4. Cache, output isolation, and dry-run

The actual Natural seed-42 CLI dry-run returned `PREFLIGHT_VALIDATED_NOT_RUN`. It reported `legacy_cache_used: false`, `training_started: false`, the 11 expected model names, the correct Natural artifact paths and supports, and zero split overlaps. The requested output path did not exist before or after the dry-run; no output directory or run manifest was created. The clean runner directly loads the selected NPZ bundle and has no automatic fallback to historical CSV sampling or cache artifacts. The Rare-Class output path and its seed-specific support guard are retained.

The dry-run recommended command is recorded in the terminal output but was **not** executed. This report grants no authorization to train.

## 5. Tests

- Focused clean-runner tests: **17 passed** before the final full-suite run.
- Full regression suite (`python -m pytest tests -q`): **186 passed**, one expected scikit-learn warning about a predicted class absent from `y_true`.
- The suite initially exposed a compatibility assertion for an unsupported class that was predicted: the project expects its F1 to be zero while its Recall is not estimable. The implementation was aligned with that convention and the full suite was rerun successfully.
- Natural seed-42 dry-run: **PASS**. No experiment training or kernel calculation occurred.

## 6. Assessment

| Check | Status | Evidence |
|---|---|---|
| Explicit Natural and Rare-Class config allowlist | PASS | Other configs rejected; selected YAML protocol checked against its allowlisted path. |
| Natural clean artifact, source fingerprint, support, and split checks | PASS | Actual CLI dry-run validated manifest/artifacts and reported zero overlaps. |
| Rare-Class-specific Malware=88 assertion scoped correctly | PASS | Guard applies only to Rare-Class seed 42. |
| Fixed nine-class primary Macro-F1 and observed-class diagnostic | PASS | Validation sweep, model metrics, manifest, and regression tests use/record explicit semantics. |
| Zero-support class interpretation | PASS | Recall/F1 not estimable without true support; unsupported false-positive predictions are recorded as zero F1. |
| Output/cache isolation | PASS | New output absent; no legacy cache; dry-run made no directory or result files. |
| Regression suite | PASS | 186 passed. |
| Natural E1 model training | NOT RUN | Intentionally not authorized in this task. |

**Final readiness:** Natural seed-42 clean E1 runner preflight is ready. The protocol's absent training classes and tiny Web/BruteForce test supports remain scientific limitations and must be stated in any later results. Do not infer performance from this preflight; it contains no trained model output.
