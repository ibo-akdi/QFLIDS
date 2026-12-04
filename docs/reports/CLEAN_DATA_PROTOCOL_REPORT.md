# Clean Data Protocol and Leakage Remediation Report

**Completed:** 2026-10-28  
**Scope:** Source-content grouping, new natural-prior and rare-class sample artifacts, strict opt-in loader validation, train-only preprocessing check, regression tests.  
**Not performed:** Model training, E1–E9 reruns, metric recomputation, manuscript edits, or changes to historical results.

## Executive summary

A deterministic content-grouped data protocol was implemented and applied to the CICIoT2023 train, validation, and test CSVs. The identity key uses the ordered 46-feature schema and exact finite float64 values in little-endian form; signed zero is normalized, no decimal rounding is used, and labels are checked separately. The split priority is **test > validation > train**. Thus an identical feature group is retained only in its highest-priority source split. Feature groups with conflicting labels cause the clean materialization to stop; none were found.

All six requested protocol/seed combinations were materialized: natural-prior and rare-class protocols, each with seeds 42, 123, and 2026. Every sample contains train/validation/test sizes of 600/1,000/5,000. Strict loader validation passed for all six and the full test suite passed (169 tests). No model was trained, so this work establishes sampling and data-integrity properties only; it does not validate or update any predictive result.

## Source CSVs and content-group audit

The source files were read in chunks. Their full-file SHA-256 values below were previously computed by the direct source audit at `results/extended_validation/data_integrity_final/source_csv_overlap.json`; the clean run reused those fingerprints after confirming the same file sizes. The clean run itself reread all rows to compute canonical identities and exact duplicate payload checks. Source row totals and fingerprints:

| Split | Resolved source | Rows | Bytes | SHA-256 |
|---|---|---:|---:|---|
| Train | `C:\Users\acer\OneDrive\Masaüstü\Proje\CICIOT23\train\train.csv` | 5,491,971 | 1,623,446,296 | `ede08dc57e57369fcf35a2b1ea81b81bad0a9a2ad91bc08eceb646bd89117b04` |
| Validation | `C:\Users\acer\OneDrive\Masaüstü\Proje\CICIOT23\validation\validation.csv` | 1,176,851 | 347,921,865 | `b13775e87ef64c8dd66c910d4585323f99b1209f2508c75a0a0a8d584caf20d8` |
| Test | `C:\Users\acer\OneDrive\Masaüstü\Proje\CICIOT23\test\test.csv` | 1,176,851 | 347,958,926 | `15aeb1f47a7bd3e3fc394d18d7b196b3640329abaae65d5220df4def6119bfc6` |

Each file has 46 numeric feature columns plus `label`, with the same ordered feature schema. NaN/Inf or empty labels are rejected in clean mode; the scanned files had no non-finite feature values or null labels according to the source audit. The canonical feature ID excludes the label so label conflicts are detectable rather than being hidden by label-inclusive identity.

| Source split pair | Shared unique feature groups | Conflicting labels among same-feature groups |
|---|---:|---:|
| Train–validation | 57,744 | 0 |
| Train–test | 57,847 | 0 |
| Validation–test | 12,422 | 0 |

Within-source duplicate excess rows are 134,565 (train), 6,297 (validation), and 6,384 (test). Exact canonical payload bytes were compared for repeated feature IDs during the clean materialization pass; hash matches had equal feature payloads. The three pairwise source overlaps agree with the previous raw-source audit. These are content duplicates, not proof of repeated physical network events: CICIoT source files provide no persistent event/flow identifier.

After within-file deduplication and priority assignment, unique source groups before priority were 5,357,406 (train), 1,170,554 (validation), and 1,170,467 (test). The final disjoint owner pools contain 5,241,815 train groups, 1,158,132 validation groups, and 1,170,467 test groups. The reductions are attributable to within-file duplicate removal and higher-priority ownership; source rows were not modified.

## Sampling protocols and achieved support

Sampling is deterministic and without replacement. Each raw-label target follows the source config’s total size and per-raw-label floor, capped by the available clean owner-pool support. Candidate feature groups are ordered by canonical ID; a versioned SHA-256-derived seed initializes NumPy PCG64 for each protocol/seed/split. Source row indices, sampled supports, algorithm version, config hash, source fingerprints, and sample fingerprints are recorded in manifests.

All seeds in a given protocol have the same class support counts because the clean source pools and deterministic quota allocation are fixed; the selected row identities differ by seed. Grouped nine-class supports are:

| Protocol | Split | Benign | DDoS | DoS | Mirai | Recon | Spoofing | Web | BruteForce | Malware |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Natural | Train (600) | 14 | 438 | 104 | 34 | 4 | 6 | 0 | 0 | 0 |
| Natural | Validation (1,000) | 23 | 729 | 173 | 56 | 8 | 11 | 0 | 0 | 0 |
| Natural | Test (5,000) | 118 | 3,637 | 868 | 284 | 37 | 52 | 3 | 1 | 0 |
| Rare-class | Train (600) | 10 | 356 | 64 | 30 | 50 | 20 | 50 | 10 | 10 |
| Rare-class | Validation (1,000) | 20 | 546 | 94 | 60 | 100 | 40 | 100 | 20 | 20 |
| Rare-class | Test (5,000) | 100 | 2,825 | 501 | 300 | 453 | 200 | 433 | 100 | 88 |

The rare-class config requests raw-label floors of 10/20/100 for train/validation/test. The clean test owner pool has only 88 `Backdoor_Malware`, 53 `Recon-PingSweep`, and 33 `Uploading_Attack` groups; these three raw-label test quotas are capped at available support rather than fabricated or duplicated. Thus grouped Malware support is 88, and Recon/Web still include other raw labels. Natural-prior sampling has no raw-label floor; its train and validation samples therefore contain no Web, BruteForce, or Malware groups, and its 5,000-row test sample contains only 3 Web, 1 BruteForce, and 0 Malware examples. Those natural-protocol results cannot support meaningful rare-class performance claims for absent or very-low-support classes.

The detailed per-seed, per-split category supports are in `results/clean_data_validation/class_supports.csv`; raw-label supports and selected source row indices are in each seed manifest and `clean_protocol_summary.json`.

## Loader, preprocessing, and landmark safeguards

The new `DataConfig.clean_protocol` option is disabled by default. Existing configurations retain their legacy independent-source sampling path. The two new configs, `configs/academic_natural_clean.yaml` and `configs/academic_rare_class_clean.yaml`, select the strict path and the generated artifact directory.

In clean mode, both `build_quantum_dataset` and the opt-in `build_federated_preprocessed_dataset` load only materialized clean split artifacts, verify each stored feature ID against its raw features and ordered schema, check exact requested sizes and matching schemas, then fail closed on within-split duplicates, label conflicts, or any of the three cross-split overlaps before preprocessing. Legacy warning-only checks remain unchanged for legacy configs. Regression tests cover both loader paths, all split pairs, duplicates, conflicting labels, non-finite values, identity tampering, deterministic seed streams, and strict-loader failure.

For all six protocol/seed combinations, the actual clean loader completed with 600/1,000/5,000 rows. The existing `GlobalPreprocessor.fit` call receives only `X_train`; validation and test are transformed after fit. This was confirmed in the implementation and by running the loader for every generated artifact. The federated-statistics path was exercised with a synthetic fixture to verify it also honors clean artifacts and strict checks; it was not run over the full CICIoT samples. The clean configs retain `landmark_source: synthetic`; the server-side Nyström initializer creates synthetic anchors from a seed and does not inspect test rows. No kernel or model was run in this task.

## Artifacts created

- `configs/academic_natural_clean.yaml`
- `configs/academic_rare_class_clean.yaml`
- `src/clean_data_protocol.py`
- `scripts/build_clean_data_protocol.py`
- `tests/test_clean_data_protocol.py`
- `results/clean_data_validation/clean_protocol_summary.json`
- `results/clean_data_validation/source_overlap.csv`
- `results/clean_data_validation/source_duplicate_summary.csv`
- `results/clean_data_validation/class_supports.csv`
- `results/clean_data_validation/artifact_validation.json`
- `results/clean_data_validation/{natural_prior,rare_class}/seed_{42,123,2026}/{train,validation,test}.npz`
- Per-seed `manifest.json` plus loader-only preprocessing validation artifacts under `results/clean_data_validation/loader_validation/`.
- This report: `CLEAN_DATA_PROTOCOL_REPORT.md`.

No source CSV, legacy config, prior result directory, or manuscript was modified. A temporary SQLite index used for grouping was removed after successful artifact creation.

## Validation status

| Criterion | Status | Evidence |
|---|---|---|
| Canonical identity uses ordered features, exact float64 values, excludes label | PASS | `src/clean_data_protocol.py`; repeated source payload verification |
| Source cross-split overlaps and within-source duplicates counted | PASS | `clean_protocol_summary.json`; `source_overlap.csv`; `source_duplicate_summary.csv` |
| Conflicting labels detected and fail-closed behavior implemented | PASS | 0 observed; unit tests exercise conflict failure |
| Natural and rare clean samples materialized for all three seeds | PASS | 18 NPZ split artifacts and manifests |
| Sample sizes and pairwise/sample uniqueness checks | PASS | 18 artifact rechecks plus 6 loader validations; `artifact_validation.json` |
| Rare per-label floor fully met | PARTIAL | Malware test availability is 88, below requested 100; capped to available support |
| Train-only scaler/PCA fitting | PASS | code path and six clean-loader runs |
| Test-independent landmark source | PASS (static/config) | clean configs use `synthetic`; initialization code does not consume test data |
| Deterministic selection | PASS | versioned PCG64 seed stream, sample hashes, unit test |
| Event-level independence | NOT VERIFIED | no persistent event/flow IDs in source CSVs |
| Predictive performance after cleaning | NOT VERIFIED | no model training or experiment rerun was authorized/performed |

## Tests and next required validation

The full regression suite command `pytest tests -q` completed with **169 passed, 1 warning**. The warning is an existing scikit-learn metric warning in `test_federation_calibration.py` about predicted classes absent from the true labels; no test failed. Targeted clean-protocol and sampling tests passed before the full run.

Historic E1–E9 metrics still refer to their original sampled data and have not been recomputed. Before treating results as clean-protocol results, rerun model selection and final evaluation using these new clean configs. At minimum, revalidate both E1 natural-prior and rare-class baselines, then rerun each E2–E9 comparison whose claims will remain in the paper on matched clean samples. Preserve historical outputs and report the new runs separately. In particular, do not infer rare-class performance from the natural-prior clean sample where train/validation support is zero.

## Final decision

**Data-cleaning implementation and sample generation: PASS.** Source-level content overlaps are removed from the generated train/validation/test samples; all sample-level duplicate and overlap checks pass. The cleaning rule is deterministic, label conflicts are fail-closed, and legacy behavior is opt-in compatible.

**Research result validity after cleaning: NOT VERIFIED pending model revalidation.** No clean-data model experiment was run. Event-level independence is also not established because stable flow/event IDs are absent. Existing E1–E9 results must not be relabeled as clean-data results or assumed unaffected.
