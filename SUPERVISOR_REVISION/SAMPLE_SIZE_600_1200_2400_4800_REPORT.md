# Training-sample-size study (600–4800)

## Status and protocol

Execution: COMPLETED for 12 seed×size data/model cells (seeds 42/123/2026; n=600/1200/2400/4800). Train subsets are nested within each seed; validation (1000) and test (5000) remain fixed within seed. Preprocessing is fit independently on each training subset only. All selected hyperparameters use validation; test is scored after selection and final refit. Existing E1/E2/E3 artifacts were read-only.

Clean sample manifest SHA-256: `d1a601c19f2af18f59d2ac7449e697c8eee76827efc72fea86702a5d0a6441b1`. Run results SHA-256: `5f49d0abb840baac929460bf3270b0a44aeb0fd69572038f017beda0295e066a`.

The original 600 training rows for seeds 42/123/2026 were checked against the corresponding E1 clean artifacts by exact feature-identity set. New 1200–4800 rows are nested enlargements selected from deduplicated source-owned training groups. New seeds 31415 and 27182 use newly sampled clean splits and are not direct repeats of prior E1 conditions.

## Fixed-9 Macro-F1 across the three sample-size seeds

| Train n | Classical RBF-SVM PCA4 | Quantum Nyström-SVC PCA4 | LightGBM PCA4 | LightGBM raw46 |
|---:|---:|---:|---:|---:|
| 600 | 0.2136 ± 0.0610 | 0.1805 ± 0.0428 | 0.5073 ± 0.0239 | 0.6603 ± 0.0498 |
| 1200 | 0.1744 ± 0.0445 | 0.1322 ± 0.0537 | 0.4043 ± 0.0062 | 0.6687 ± 0.0223 |
| 2400 | 0.2342 ± 0.0239 | 0.1962 ± 0.0414 | 0.4122 ± 0.0259 | 0.6256 ± 0.0063 |
| 4800 | 0.2652 ± 0.0366 | 0.1997 ± 0.0332 | 0.4080 ± 0.0047 | 0.6092 ± 0.0041 |

Values are mean ± sample SD (`ddof=1`) across three seed runs. This is descriptive and the seeds share one source pool. Exact quantum-kernel SVC was run at n=600 and 1200 only; n=2400/4800 were predeclared NOT RUN because full precomputed-kernel SVC cost scales quadratically in kernel storage and worse-than-linear fit cost. The Nyström quantum method is a distinct approximate model and is evaluated at every sample size.

## Exact-kernel computational boundary

| Train n | Exact quantum SVC |
|---:|---|
| 600 | Completed |
| 1200 | Completed |
| 2400 | NOT RUN — predeclared n≤1200 boundary; Nyström arm covers this size |
| 4800 | NOT RUN — predeclared n≤1200 boundary; Nyström arm covers this size |

## Interpretation and limits

Increasing n does not produce a uniformly monotone Macro-F1 curve for the quantum Nyström arm across the observed sizes/seeds. Some seeds improve at larger sizes while others fluctuate; thus the low utility cannot be attributed to sample size alone. Classical RBF-SVM and both LightGBM controls are reported under the same clean split protocol, but LightGBM raw46 has a larger feature budget and is not a matched feature-count comparison. Classical PCA4 RBF-SVM versus quantum Nyström PCA4 is the primary matched input-dimensionality comparison; exact quantum SVC is shown separately.

No inference of statistical significance or generalization beyond this CICIoT2023 source pool is made. Per-class supports, metrics, confusion matrices, selected parameters and runtime are preserved in `results/supervisor_revision/sample_size_study/runs_attempt02/results.json`; sample artifacts and supports are in `data_attempt02/data_manifest.json`.



## Per-seed nine-class training support by size

| Seed | n | Benign | DDoS | DoS | Mirai | Recon | Spoofing | Web | BruteForce | Malware |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 600 | 10 | 356 | 64 | 30 | 50 | 20 | 50 | 10 | 10 |
| 42 | 1200 | 18 | 821 | 184 | 37 | 50 | 20 | 50 | 10 | 10 |
| 42 | 2400 | 49 | 1696 | 400 | 115 | 50 | 20 | 50 | 10 | 10 |
| 42 | 4800 | 108 | 3458 | 818 | 256 | 50 | 40 | 50 | 10 | 10 |
| 123 | 600 | 10 | 356 | 64 | 30 | 50 | 20 | 50 | 10 | 10 |
| 123 | 1200 | 18 | 821 | 184 | 37 | 50 | 20 | 50 | 10 | 10 |
| 123 | 2400 | 49 | 1696 | 400 | 115 | 50 | 20 | 50 | 10 | 10 |
| 123 | 4800 | 108 | 3458 | 818 | 256 | 50 | 40 | 50 | 10 | 10 |
| 2026 | 600 | 10 | 356 | 64 | 30 | 50 | 20 | 50 | 10 | 10 |
| 2026 | 1200 | 18 | 821 | 184 | 37 | 50 | 20 | 50 | 10 | 10 |
| 2026 | 2400 | 49 | 1696 | 400 | 115 | 50 | 20 | 50 | 10 | 10 |
| 2026 | 4800 | 108 | 3458 | 818 | 256 | 50 | 40 | 50 | 10 | 10 |
| 31415 | 600 | 10 | 356 | 64 | 30 | 50 | 20 | 50 | 10 | 10 |
| 31415 | 1200 | 18 | 821 | 184 | 37 | 50 | 20 | 50 | 10 | 10 |
| 31415 | 2400 | 49 | 1696 | 400 | 115 | 50 | 20 | 50 | 10 | 10 |
| 31415 | 4800 | 108 | 3458 | 818 | 256 | 50 | 40 | 50 | 10 | 10 |
| 27182 | 600 | 10 | 356 | 64 | 30 | 50 | 20 | 50 | 10 | 10 |
| 27182 | 1200 | 18 | 821 | 184 | 37 | 50 | 20 | 50 | 10 | 10 |
| 27182 | 2400 | 49 | 1696 | 400 | 115 | 50 | 20 | 50 | 10 | 10 |
| 27182 | 4800 | 108 | 3458 | 818 | 256 | 50 | 40 | 50 | 10 | 10 |

Counts are derived by applying the repository 34-to-9 `LABEL_TAXONOMY` mapping to each manifest’s sampled raw-label support. Holdout class supports are invariant across sizes within each seed; the clean package manifest records them and exact NPZ hashes.
