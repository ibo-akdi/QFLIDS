# E2 Clean Runner Readiness Report

**Decision: READY for a separately authorized E2 clean seed-42 execution. No E2 training was started in this task.** The review implemented an isolated E2 runner, pinned its protocol and inputs, tested the fail-closed paths, and completed a real dry-run. This readiness decision covers the runner and the selected reference protocol; it is not evidence of clean E2 model performance.

## 1. Selected historical E2 reference

The selected reference is the three-seed aggregation study recorded under `results/e2_multiseed_aggregation_seed42_123_2026_20261020/`. Its seed-42 manifest and report specify the rank-16, kernel-subsample-64, learning-rate-0.20, three-local-epoch, up-to-five-round comparison of `fed_sample` and `fed_class_noise`, with a centralized Nyström rank-16 SVC control. The clean pilot deliberately runs only seed 42. It does not reproduce the earliest E2 pilot or combine its results with that pilot.

The chosen historical reference used pre-clean data. Clean E2 is a new validation on clean rare-class seed-42 artifacts, not a bitwise reproduction of the historic scores. E1 and E2 clean runs use the same raw split artifacts, while their estimators and optimization objectives remain different.

## 2. Confirmed protocol parameters

| Item | Clean E2 seed-42 setting | Evidence / qualification |
|---|---|---|
| Protocol and split sizes | Rare-Class Clean; 600 train / 1,000 validation / 5,000 test | Pinned YAML and verified NPZ artifacts |
| Seed | 42 only | CLI validation rejects other seeds |
| Clients and participation | 3 clients; clients 0, 1, 2 participate each round (3/3) | Dry-run partition and pinned reference configuration |
| Partition | Deterministic class-stratified IID | Built with `iid_partition_indices`; `dirichlet_alpha=0.5` is retained as a config field but is not used by this IID partition |
| Nyström | Synthetic landmarks; requested and realized feature dimension/rank 16; kernel subsample 64 | Clean execute path checks 16 landmarks and 16 transform columns; dry-run does not generate landmarks |
| Federated optimizer | SGD; learning rate 0.20; 3 local epochs; regularization 0.20; Crammer–Singer | Pinned config and explicit runner arguments |
| Maximum rounds | 5 | Explicit runner argument and config |
| Aggregation arms | `fed_sample`, `fed_class_noise` | Both use the same clean split, client partition plan, generated landmark/transform provenance, and seeded initial state; execute path checks hashes |
| Central control | Precomputed-kernel SVC over shared Nyström features, C=5, balanced class weights | Uses same train/validation/test splits, train-fitted preprocessing, and the same synthetic landmark transformation; it is not the federative optimizer |
| Checkpoint selection | Validation fixed-nine-class Macro-F1; tie: validation Balanced Accuracy; remaining tie: earlier/fewer round | Implemented as a Macro-F1 primary comparator with optional BA tie-break; full tie retains the earlier checkpoint |
| Privacy / noise | `locality`; DP noise off; quantum readout noise off | Locality is a software protocol label, not DP, secure aggregation, or process isolation |

The earliest E2 pilot had different settings (rank 8, subsample 8, two rounds, and code-default optimizer settings); later rank/optimization diagnosis used other combinations. Those historical phases are not silently substituted for the selected three-seed aggregation reference. The new clean YAML declares the selected reference values explicitly.

## 3. Changed files and runner behavior

The implementation is limited to the clean E2 path and the validation tie-break option it needs:

- `configs/e2_clean_rare_seed42_reference.yaml` — separate, pinned clean seed-42 E2 configuration; existing E1 clean YAMLs remain unchanged.
- `src/clean_e2_runner.py` — fail-closed request validation, clean artifact/E1 identity checks, deterministic partition validation, dry-run summary, explicit execute path, and run-manifest/result writing.
- `scripts/run_clean_e2_pilot.py` — CLI entry point requiring `--config`, `--seed`, `--output`, and exactly one of `--dry-run` or `--execute`.
- `src/federation.py` — records validation Balanced Accuracy from the validation confusion matrix and optionally uses it as a secondary checkpoint criterion. The default remains disabled so existing callers keep their previous selection behavior.
- `tests/test_clean_e2_runner.py` — focused fail-closed, artifact, partition, provenance, checkpoint-selection, and CLI tests.

The runner accepts only the pinned YAML, seed 42, and `results/clean_revalidation/e2_rare_seed42/`. It rejects a pre-existing output directory, legacy CSV fallback, protocol drift, and execution without an explicit `--execute`. Dry-run does not create the output directory, fit preprocessing, calculate kernels, generate landmarks, train models, or write run results. The actual execute branch was not invoked and is therefore not represented as experimentally verified.

## 4. Clean artifact validation and E1 data equality

The dry-run revalidated the clean seed-42 manifest, source CSV fingerprints, split artifact fingerprints, dimensions, class order/supports, sample identity, and split disjointness. It also compared the three NPZ fingerprints and clean manifest fingerprint against the E1 clean seed-42 run manifest.

| Split | Shape | Artifact SHA-256 | Overlap with other splits |
|---|---:|---|---:|
| Train | 600 × 46 | `3b6adc3338258001fb06beb9bfbae319d4cc04097de3b711a0b4977dcfe6bacb` | 0 |
| Validation | 1,000 × 46 | `d1518519627f0ed22aad28ce6b5204510ef0184b718bf89e212fc4ea49d18f44` | 0 |
| Test | 5,000 × 46 | `3c3b39575b187d05f4c3249c6898d3c0565f3062651091f50fda45739545db92` | 0 |

The E1 clean artifact match was `true`; clean manifest SHA-256 was `974ea39c0640e9700eb15677a4fee2625258ff5231ee4fb7e5b47ef5c129db0f`. The class order is Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware. Test Malware support is 88.

The observed client partition contained 204, 200, and 196 rows. Each train row is assigned once, with no repeated index. Client partition hashes were recorded in the dry-run summary. This is a deterministic software partition, not a physical client isolation guarantee.

## 5. Preprocessing, kernel and Nyström behavior

The clean runner calls the clean data loader, which loads the explicit NPZ artifacts and fits preprocessing on training data only; validation and test are transformed. On execute, the serialized preprocessing artifact hash is compared with the corresponding E1 clean seed-42 artifact. The central SVC and both federated arms are intended to share this train-fitted representation.

The selected run creates synthetic landmarks during execution, not during dry-run. It computes one shared Nyström transform and checks the transform and landmark hashes in each federated method's manifest. It also checks that the realized landmark count and transform width are both 16. “Rank 16” here denotes the configured/realized Nyström feature dimension; this is not a claim that the empirical kernel has effective rank 16.

The actual kernel call uses the project's fixed four-qubit fidelity feature map. YAML values `kernel_type=iqp_zzfm` and `n_layers=2` are descriptive configuration fields and are not passed through as runtime arguments to `compute_kernel_matrix`; they must not be reported as independently varied effective parameters. The execute path records the actual generated landmark and transform hashes. No kernel computation occurred in the completed dry-run.

## 6. Aggregation comparison scope

`fed_sample` uses sample-count weighting. `fed_class_noise` uses the existing class-coverage and structural kernel-quality weighting in addition to sample weighting (with the configured exponents 0.5 and 0.5). The latter does not mean quantum noise is active; both noise mechanisms are disabled in this run. The methods are compared as two existing aggregation policies, not as a new algorithm.

The execute path resets Python and NumPy seeds before each arm, then verifies shared client partition hashes, landmark hash, Nyström transform hash, and initial federated state hash. The actual aggregation weights, per-round validation metrics, selected checkpoint, runtime, communication bytes, and test metrics are recorded only if an authorized execute run occurs.

## 7. Central Nyström control and interpretation

The central control trains an SVC with a precomputed kernel formed from the shared Nyström feature representation. The federated arms optimize local linear multiclass SVM updates with SGD and aggregate model updates. Thus, even with shared input rows, preprocessing, landmarks, and feature transform, the central SVC and federated models do not optimize the same objective/solver. Their performance difference cannot be attributed solely to federation. The clean pilot does not include local-model baselines; they were not part of the selected aggregation reference and no additional baseline was added.

## 8. Validation/test separation and data locality

Federated checkpoints are selected from validation metrics only: fixed-nine-class Macro-F1 first, Balanced Accuracy as a tie-break, and the earlier round if both are tied. The central SVC has fixed settings rather than a validation hyperparameter search. Test evaluation occurs after the federated validation-selected state is chosen; test labels are not part of the checkpoint comparator. The code is a single-process simulation and has access to split objects in the same process. It does not establish real client/server process isolation, secure aggregation, or end-to-end privacy.

## 9. Cache and output isolation

The clean E2 runner reads only the allowlisted clean NPZ artifacts and pinned config. It has no fallback to historic CSV sampling, E2 cache, kernel matrices, or checkpoints. The dry-run reported `legacy_cache_used=false`, `output_exists=false`, and `training_started=false`. A follow-up filesystem check confirmed that `results/clean_revalidation/e2_rare_seed42/` was not created. Historic E1/E2 output directories were not used as destinations.

## 10. Tests and dry-run results

| Validation | Result |
|---|---:|
| Focused clean E2 runner tests, final code state | **18 passed** |
| Full regression suite, final code state | **204 passed, 1 warning** in 72.13 s |
| Warning | scikit-learn notes predictions include a class absent from `y_true` in `test_multiclass_metrics_include_predicted_only_classes_and_fixed_label_fpr`; this was a warning, not a failure |
| Seed-42 clean dry-run | **PASS**, `PREFLIGHT_VALIDATED_NOT_RUN` |
| Output created / training started | **No / No** |

The dry-run verified config SHA-256 `283e4f90112e2a3e5ce6be612b5a31339630e34d2aff6502d76427f75f034a55`, artifact and source fingerprints, the E1 match, split overlap zero, expected supports, the 3-client partition, configured optimizer/protocol, and the model/aggregation list. It did not compute a kernel or train a model.

## 11. PASS / PARTIAL / FAIL assessment

| Item | Status | Evidence / limitation |
|---|---|---|
| Clean seed-42 source and NPZ identities; dimensions; class order/supports | PASS | Revalidated by actual dry-run; NPZ hashes match E1 clean run manifest |
| Train/validation/test disjointness and full client partition coverage | PASS | Dry-run reported zero split overlap; deterministic partition assigned every train row once |
| Fail-closed CLI, config/seed/output allowlist and legacy fallback rejection | PASS | 18 focused tests and actual dry-run; output directory remained absent |
| E2 reference protocol pinned explicitly | PASS | New YAML and runner enforce the selected three-seed aggregation reference settings |
| Shared aggregation provenance checks | PASS (code path) | Execute branch checks partition, landmarks, transform and initial-state hashes; actual experiment has not run |
| Train-only preprocessing and test-independent landmark construction | PASS (implementation path) | Clean loader and synthetic landmark source; actual artifacts/hashes are generated only on execute |
| Kernel `kernel_type` / `n_layers` YAML fields as active runtime controls | PARTIAL / not active | Fixed kernel call does not accept these fields; report actual fixed four-qubit map only |
| Central vs federated estimator isolates federation effect | PARTIAL | SVC and federated SGD optimize different objectives/solvers |
| Actual clean E2 model performance and runtime | NOT RUN | No training was authorized in this task |
| Real distributed locality, secure aggregation, or formal end-to-end DP | NOT PROVIDED | Single-process simulation; `locality` mode is not a privacy guarantee |

## 12. Remaining scientific limitations

1. This readiness exercise does not establish E2 results on clean data; a separately authorized execute run is still required.
2. The pilot is one seed and one rare-class sampling protocol (600/1,000/5,000); it cannot support multi-seed or natural-prior generalization claims.
3. The three-client partition is class-stratified IID, not a Dirichlet Non-IID experiment. The configured alpha value is not active for this partition.
4. The central SVC and federated SGD estimators have different optimization objectives, so their score gap is not a pure federation effect.
5. A fixed four-qubit simulated fidelity kernel and synthetic Nyström landmarks are used; no physical quantum hardware is involved.
6. `privacy.mode=locality` does not provide DP, secure aggregation, or end-to-end privacy; execution is in one process.
7. YAML `kernel_type` and `n_layers` fields are not runtime controls in the current kernel function call path.

## 13. Readiness and safe execute command

**E2 runner readiness: READY for the authorized clean Rare-Class seed-42 run.** This is a readiness status only. The requested dry-run passed and all checks were repeated after the final code adjustment. No E2 training, landmark generation, kernel computation, output creation, or metric production occurred.

The command below is the verified command printed by the dry-run. It was **not executed**:

```powershell
.\.venv-py310\Scripts\python.exe scripts/run_clean_e2_pilot.py --config configs/e2_clean_rare_seed42_reference.yaml --seed 42 --output results/clean_revalidation/e2_rare_seed42 --execute
```

The runner itself requires this explicit `--execute` flag; this report does not grant or imply authorization to run it.
