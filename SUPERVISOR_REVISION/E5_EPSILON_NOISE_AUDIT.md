# E5 epsilon, Gaussian scale, and utility audit

## Code-path result

`src/clean_e5_runner.py::_accounting` divides each total target epsilon and delta by five rounds, uses sensitivity bound `2C` for `C=1`, and calls `src.federation.calibrate_analytic_gaussian_sigma`. The recorded targets and calibration are: ε=0.5 → σ=69.3889211455; ε=1 → 36.4183752236; ε=2 → 19.0983909338; ε=5 → 8.1611864312. Thus σ decreases as target ε increases, as expected under this calibration. This is client-update perturbation accounting under the frozen replacement-adjacency/basic-composition assumptions; it is not an end-to-end deployment DP guarantee.

The client path trains locally, forms the joint coefficient/bias update, clips it, then adds calibrated Gaussian noise when `privacy_mode="dp"`; secure mode uses an OS-backed `SystemRandom` sampler. Existing tests cover the exact sigma table and condition dispatch. Additional regression test now asserts strict monotonic decline of calibrated σ over the frozen epsilon grid.

## Recorded utility and remaining uncertainty

The existing 18-run clean report gives mean fixed-9 Macro-F1 of 0.065236, 0.056951, 0.048308, and 0.038977 at ε=0.5, 1, 2, and 5, respectively. Each seed–epsilon cell currently contains one secure RNG realization. All noisy-condition seed-matched differences versus clip-only were negative in that realized matrix, but a single draw per cell cannot identify noise-draw variability or establish that the monotone utility pattern is a general law.

A two-follow-up-replicate extension is enabled with an explicit, isolated `--replicate 2|3` path under `results/supervisor_revision/e5_noise_recheck/`; the frozen scientific config, data, seed, epsilon, clipping, and mechanism remain unchanged. It reruns only the four noisy conditions across the three existing seeds. Each run has its own output/checkpoint, is dry-run gated, and uses secure OS randomness. Combined with the existing realization, this gives three observed noise draws per seed–epsilon cell if all 24 follow-ups complete. It is a limited empirical repeatability check, not formal DP validation; repeated releases over the same data also compose.

## Privacy boundary

No client-level norm, raw update, sampled noise, or secure RNG state is persisted. This preserves the existing data-minimizing output boundary; therefore the fraction of updates actually clipped remains unmeasured.


## Repeat-experiment results (new isolated runs)

Two additional secure-RNG realizations were executed for each of the 12 seed×epsilon cells (24 runs). Together with the original completed realization, there are three draws per seed×epsilon. Fixed data/model seeds and protocol were retained; secure noise remains OS-backed and intentionally unseeded. The separate summary artifact is `results/supervisor_revision/e5_noise_recheck/repeated_noise_summary.json`. All 36 run artifacts passed re-audit: COMPLETED manifest, exact result/checkpoint hashes, selected/final state equality, correct sigma, test-after-selection, clean output/cache policy, and confusion-matrix metric recomputation.

| Target ε | Sigma | Macro-F1 across 9 seed×draw runs (mean ± sample SD) | BA (mean ± sample SD) | Accuracy (mean ± sample SD) | Weighted-F1 (mean ± sample SD) |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 69.3889211455 | 0.074400 ± 0.040374 | 0.149666 ± 0.040495 | 0.254356 ± 0.255230 | 0.175294 ± 0.216206 |
| 1 | 36.4183752236 | 0.069678 ± 0.033011 | 0.150557 ± 0.050006 | 0.194667 ± 0.221544 | 0.133838 ± 0.193002 |
| 2 | 19.0983909338 | 0.053154 ± 0.037868 | 0.144517 ± 0.057855 | 0.135444 ± 0.169705 | 0.072678 ± 0.146242 |
| 5 | 8.1611864312 | 0.067657 ± 0.038480 | 0.125307 ± 0.015992 | 0.287378 ± 0.269559 | 0.208577 ± 0.224361 |

| Target ε | Paired Macro-F1 change vs clip-only, mean ± SD across 3 seeds | Mean within-seed draw SD | Paired BA change vs clip-only, mean ± SD across 3 seeds | Mean within-seed draw SD |
|---:|---:|---:|---:|---:|
| 0.5 | -0.047310 ± 0.030387 | 0.039967 | -0.075694 ± 0.055550 | 0.037249 |
| 1 | -0.052032 ± 0.006972 | 0.024149 | -0.074803 ± 0.027127 | 0.053000 |
| 2 | -0.068556 ± 0.029979 | 0.029536 | -0.080842 ± 0.051643 | 0.051354 |
| 5 | -0.054053 ± 0.045965 | 0.035709 | -0.100053 ± 0.047026 | 0.012165 |

The repeated draws show sizable run-to-run variability in several cells. Utility means still differ from clipping-only controls, but the direction and size are seed-dependent, and one draw per original cell was inadequate to characterize that variability. Epsilon-level summaries pool only three seeds×three draws and are descriptive; draws are repeated stochastic realizations on the same data, not independent datasets. No inferential significance claim is made. The condition means do not establish a monotonic epsilon–utility law.

**Update norm telemetry remains NOT MEASURED in these production runs.** The secure E5 output contract deliberately does not persist per-client pre/post-clipping norms, clipping factors, noise vectors/norms, RNG state, or client update arrays, because such data-dependent telemetry is outside the narrow accounting boundary. The clipping-before-noise order, C=1 bound, Gaussian dispatch, and sigma are verified from code path and condition metadata; activation percentage and per-run actual noise norm cannot be reconstructed from the protected aggregate artifacts. Unit tests use synthetic updates to exercise clipping and dispatch without exposing client telemetry.
