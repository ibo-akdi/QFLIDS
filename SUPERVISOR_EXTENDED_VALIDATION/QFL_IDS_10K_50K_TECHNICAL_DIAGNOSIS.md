# QFL_IDS 10K–50K Technical Diagnosis

**Status: PARTIAL — historical 10k stop cause remains unconfirmed.** No 10k, 25k, or 50k model training was run for this diagnosis.

## 1. Scope and preserved evidence

The incomplete seed 42 / 10,000-row attempt was inspected read-only at `results/supervisor_extended_validation/central_large_attempt02/seed42_n10000/`. Its manifest is `FAILED`, with `failure_stage: incomplete_before_model_results`, no completed runs, and no completed model results. The manifest records that the operator stopped a run after no observable progress following train-only preprocessing; it explicitly leaves the cause, including resource pressure, unconfirmed. The directory contains only:

| Artifact | Bytes | SHA-256 | Meaning |
|---|---:|---|---|
| `run_manifest.json` | 872 | `9ed1479355be5c777b4dbbdb7edd4d23551744277e10bb62af5a40d27a44fb8a` | Failed/incomplete run record |
| `seed42_train10000_preprocessor.pkl` | 4,048 | `12648df5f336da95e1c5b206a469f66860f299a9ac9f4fccbdb680b52498375b` | Fitted preprocessing artifact |

There is no `results.json`, `results_partial.json`, estimator checkpoint, stage log, or per-stage RAM/time record in the failed run directory. The training NPZ remains present and unchanged: 1,821,205 bytes, SHA-256 `61df28f655b71d818c19a9a5749d7ca56f623d03ad1b8865327908c3f9b555c6`. The corresponding large-data manifest SHA-256 recorded by the run is `f95579820d29086481b4ff5c6717ad25636db51c02a26a0eef7ece07aa75a927`.

`models_trained: true` in the manifest is not evidence that a model fit completed: the runner initializes that field as true before starting model work. The absence of completed runs, results, and checkpoints is stronger evidence of incompletion.

## 2. Last confirmed stage and unconfirmed stop point

| Stage | Evidence in preserved artifacts / code order | Result |
|---|---|---|
| Load train/validation/test arrays | NPZ and manifest exist; prior preflight passed | Data integrity passed; no historical stage timestamps |
| Encode labels | Runner does this before preprocessing | Expected to precede the fitted preprocessor; no stage log |
| Fit RobustScaler/PCA/angle preprocessing on train | Persisted preprocessor and earlier console record | Completed on 10,000 × 46 training input; 6 constant columns removed, PCA reduced 40 to 4, reported explained variance 100% |
| Transform validation | Runner transforms train and validation before first model | Code order implies this precedes the first classifier; no saved timing or independent artifact for the transform |
| First model: PCA4 RBF-SVC | `run()` calls `choose_rbf()` immediately after preprocessing | The run was incomplete before any model checkpoint/result. The RBF validation grid is the first model code path, but the exact last executed instruction and number of completed candidates are unknown |
| Quantum feature map / landmarks / Kmm / Nyström | All follow RBF checkpoint persistence in `run()` | No evidence these were reached; likely not reached, but not directly logged in the failed attempt |
| Nyström gram construction / precomputed SVC | Follows quantum maps | No evidence reached |
| Exact quantum SVC | Explicitly skipped when `n > 1200` | Not run by protocol at 10k |
| LightGBM controls and result persistence | Follow preceding model branches | No evidence reached |

Thus the best-supported location is the first RBF-SVC search/final fit/inference/checkpoint segment, after preprocessing and before the first classical model checkpoint. It is not possible to distinguish a slow candidate fit, a stall, external termination, memory pressure, or another cause from the historical record. No historical runtime or peak memory is inferred.

## 3. Kernel and Nyström cost are different quantities

The implementation in `model_cell_runner.py` first computes an `N × 16` quantum landmark map, which is small. It then forms `Ktr_nys = Phi_tr @ Phi_tr.T` and passes that dense `N × N` matrix to `SVC(kernel="precomputed")`. Therefore, the fitted classifier is not operating only on the compact `N × 16` representation: the implementation reconstructs a dense similarity matrix and incurs quadratic storage and precomputed-kernel solver cost.

For float64 storage, one square training Gram matrix costs `N² × 8` bytes. The validation-by-training matrix costs `N × 1,000 × 8` bytes. These are lower bounds for those arrays only; they exclude simultaneous source arrays, feature maps, scaler/PCA objects, libsvm copies/cache, Python/runtime overhead, checkpoints, and other processes.

| Train N | `N × 16` float64 feature map | One `N × N` float64 train Gram | `1,000 × N` validation Gram |
|---:|---:|---:|---:|
| 10,000 | 1.28 MB | 800 MB (0.745 GiB) | 80 MB |
| 25,000 | 3.20 MB | 5,000 MB (4.657 GiB) | 200 MB |
| 50,000 | 6.40 MB | 20,000 MB (18.626 GiB) | 400 MB |

The exact full quantum Gram is not computed for `N > 1,200`; that branch is explicitly skipped. This does not remove the dense `N × N` matrix created from Nyström features. The matrix multiplication itself is `O(N²m)` for `m=16`; precomputed SVC storage is `O(N²)`, and kernel SVC fit time can grow between roughly quadratic and cubic depending on data/support vectors and solver behavior. These are complexity descriptions, not measured timings for 10k–50k.

The 12-candidate RBF selection (4 C values × 3 gamma values) is earlier in the execution order and also uses SVC repeatedly. It does not materialize the application-level dense Gram in this code, but each fit still has nonlinear SVC solver cost and a cache. The final RBF estimator is fit once more after validation selection. No RBF model checkpoint is written until after final fit, validation/test inference, and metric computation.

## 4. Quantum kernel state and repeated work

`src/quantum_kernel.py::compute_kernel_matrix` computes ideal feature states for the input rows and landmarks, then evaluates the cross-kernel through vectorized state inner products. The state array for `N+16` four-qubit complex128 states is approximately 2.56 MB at 10k and 12.8 MB at 50k; the `N × 16` float64 cross-kernel is 1.28 MB and 6.4 MB respectively. Kmm is only 16 × 16.

The current path computes Kmm and separate train, validation, and test maps. Landmark statevectors are recalculated per call rather than held in a cross-call cache; the repeated 16-state work is modest compared with the large-row maps and, especially, the subsequently materialized dense train Gram. Historical runtime evidence for seed 42 at 4,800 rows records Quantum Nyström runtime 73.80 s, with Kmm 0.084 s, train map 29.57 s, validation map 5.71 s, and test map 27.94 s. This is measured at 4,800 only; it does not establish a 10k runtime because the failed 10k run does not show that it entered this branch.

## 5. Hardware snapshot and feasibility

Measured during this diagnosis (volatile system snapshot):

| Resource | Measurement |
|---|---:|
| Python | 3.10.0 |
| NumPy / scikit-learn | 2.2.6 / 1.7.2 |
| CPU | 4 physical / 8 logical cores |
| Installed RAM | 17,002,713,088 bytes (about 15.84 GiB) |
| Available RAM at measurement | 1,176,141,824 bytes (about 1.10 GiB; 93.1% used) |
| C: free space | 179,392,999,424 bytes (about 167.1 GiB) |

An earlier Windows API snapshot in this task measured pagefile capacity 32,571,969,536 bytes, about 20.7 GB in use and 9.63 GB available. `psutil.swap_memory()` could not read Windows PDH counters in that snapshot. Pagefile figures and free RAM are system-wide and time-varying; pagefile capacity does not make an overcommitted dense SVC feasible at acceptable speed.

| N | One train Gram lower bound | Feasibility on this machine under current dense precomputed SVC |
|---:|---:|---|
| 10k | 0.745 GiB | Already structurally risky: the Gram alone consumes a large share of currently available RAM. The failed attempt stopped before evidence of reaching this array; root cause remains unconfirmed. |
| 25k | 4.657 GiB | Not feasible with current available RAM; one matrix exceeds it several-fold before copies and overhead. |
| 50k | 18.626 GiB | One matrix exceeds installed physical RAM; not feasible with this implementation and system envelope. |

No measured 10k/25k/50k end-to-end fit time exists. The 4.8k completed runtimes (RBF about 74.5 s and Quantum Nyström about 73.8 s for the recorded seed 42) are only a coarse reference. Naive quadratic-to-cubic extrapolation gives very broad, solver-dependent ranges and omits memory paging; it would be misleading to present a point estimate as a forecast. Runtime readiness for 10k is therefore **unquantified**, while the matrix-storage feasibility concerns above are directly calculable.

## 6. Rare-class support and source-count limitation

The prepared 10k and 50k artifacts confirm that the frozen Rare-Class sampler does not grow all classes proportionally. Mean 10k supports over five prepared seeds are `232 / 7,255 / 1,716 / 553 / 76 / 98 / 50 / 10 / 10`; mean 50k supports are `1,178 / 36,385 / 8,647 / 2,817 / 380 / 521 / 50 / 12 / 10` in the order Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware. The seed 42 10k manifest records Web raw-label counts of 10 each for BrowserHijacking, SqlInjection, CommandInjection, XSS, and Uploading_Attack (50 total), plus 10 DictionaryBruteForce and 10 Backdoor_Malware.

The sampler code calls `apportion_targets(counts, size, 10, seed)`, enforcing a minimum quota per raw label and preserving nested subsets. The near-constant Web/BruteForce/Malware supports are therefore visibly quota-limited in the prepared artifacts, rather than evidence that the source contains only 50/10/10 records. The original source CSV path recorded in the source manifest (`CICIOT23/train/train.csv`) is not present in this workspace. The SQLite source identity database records source identities but its raw label totals were marked `not_recounted_in_resume`; a grouped full scan was not completed because of current low-memory pressure. Consequently the exact source-level available counts for these categories remain **UNVERIFIED**. We can conclude that the prepared protocol caps these supports; we cannot conclude how much additional usable source data exists without a successful read-only source recount.

## 7. Safe instrumentation and low-cost verification

Added `SUPERVISOR_EXTENDED_VALIDATION/resource_guard.py` as an opt-in subprocess supervisor. It provides timestamped stage event capture, wall-clock timeout, sampled process-tree RSS limit, descendant termination, exclusive-create log/telemetry paths, and no retry/resume behavior. Added stage markers in `model_cell_runner.py` around preprocessing, each RBF candidate, Nyström maps and gram construction, SVC fit, LightGBM fit, checkpoint persistence, and result persistence. These markers do not change data, model, or fit parameters.

Added `tests/test_supervisor_resource_guard.py`. The synthetic checks exercise successful stage capture, timeout termination, memory-limit termination, and refusal to overwrite existing guard output. Python compilation passed and the focused suite passed: **4 passed**. No full regression suite or model experiment was run.

The guard samples process-tree RSS at a configurable interval; it is not a Windows Job Object hard commit limit, shared pages may be counted in more than one process RSS, and a short memory spike between samples could escape detection. A future model command must also use a conservative cap below available machine memory, short initial timeout, and a fresh isolated output; guard termination is recorded as failure and never retried automatically. Guard log and telemetry parent directories must already exist, and output files are created exclusively.

## 8. Lower-cost options and protocol boundary

Options that preserve the current fitted model/solver, subject to separate engineering validation:

- **Stage/RSS/time telemetry and hard timeout:** now prepared; run only on an explicitly authorized future attempt.
- **Chunked train/validation/test-to-landmark maps:** reduce peak memory for rectangular `N × 16` arrays but do not remove the later dense `N × N` Gram.
- **Statevector reuse for the fixed 16 landmarks:** avoid small repeated work across map calls; does not solve the SVC matrix bottleneck.
- **Memory-mapped Gram arrays:** can reduce resident memory pressure, but cannot make quadratic disk traffic, SVC solver copies/cache, or quadratic/cubic fit cost disappear; current solver behavior with memmaps needs validation.
- **Avoid unnecessary copies / release arrays as soon as possible:** useful constant-factor savings, no asymptotic change.

Using the `N × 16` Nyström features directly with a primal `LinearSVC` or `SGDClassifier` would avoid constructing `N × N` similarity matrices, but it changes the estimator/optimization method. It must be named as a separate protocol (for example, **Quantum-Nyström LinearSVC**) with its own predeclared hyperparameter selection, validation, and matched comparison. It is not the current `Quantum Nyström-SVC (precomputed)` result.

## 9. Lowest-cost next step and decision

The lowest-cost next step is **not** another full multi-model 10k run. First restore or explicitly locate the source CSV in a future approved audit and recount the targeted raw labels in a streaming, read-only pass. Then, if a 10k feasibility pilot is authorized, execute exactly one instrumented seed 42 cell under a conservative memory cap and short timeout, preserving the failed attempt and using a new attempt directory. The first checkpointed stage events will identify whether the RBF grid itself is the bottleneck; if it passes, telemetry can distinguish subsequent feature-map work from dense Nyström Gram/SVC work. No such run was started here.

**Technical decision:** the 10k historical failure's root cause is **UNCONFIRMED**. The runner order places the first incomplete model stage at the PCA4 RBF-SVC path; there is no evidence it reached quantum Nyström. Current dense precomputed Nyström SVC makes 25k and 50k infeasible under the observed memory envelope, and 10k remains high-risk. Keep the incomplete archive and all prior results unchanged. The prepared rare-class supports show quota caps; exact raw source support counts need a separate successful read-only recount.
