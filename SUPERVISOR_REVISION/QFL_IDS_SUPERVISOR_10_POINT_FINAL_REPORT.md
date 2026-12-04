# QFL_IDS — Supervisor 10-point scientific review and supplemental experiments

## Executive result

**PARTIAL — ADDITIONAL EXPERIMENTS REQUIRED**

Priority-1 audits are complete, and the isolated E2 checkpoint revalidation reproduced the archived metrics while adding the missing round-state provenance. The E5 Gaussian calibration is correct; repeated secure-noise runs show that the earlier epsilon–utility ordering was not a deterministic monotone law. New clean sample-size and matched-model studies completed on the declared scope. Remaining work is chiefly to broaden the newly added seeds beyond the 600-row central-model baseline, decide whether a matched federated extension is needed, and perform the later venue-template formatting. The V3 manuscript was not edited.

## Ten advisor points

| No. | Advisor question | Work completed | Evidence | Result | Status |
|---:|---|---|---|---|---|
| 1 | Why did utility decline as epsilon increased? | Audited client update path/accounting; added sigma monotonicity regression; ran two additional secure RNG realizations for each seed×epsilon cell. | `E5_EPSILON_NOISE_AUDIT.md`; 36 original+repeat run artifacts passed re-audit; sigma table below. | Sigma decreases as epsilon increases, but utility is variable and not monotone across the three draws. No calibration/code error found. Requested per-round realized norm/clipping telemetry remains NOT MEASURED under the existing privacy-minimizing artifact policy. | PARTIAL |
| 2 | How were train/validation/test created; leakage? | Revalidated source rows/fingerprints, duplicate handling, clean manifests, split overlap, train-only preprocessing. | `DATA_SPLIT_AND_LEAKAGE_AUDIT.md`; `results/supervisor_revision/clean_artifact_validation.json`. | Source CSVs contain exact feature overlaps; clean sampled artifacts are disjoint by canonical feature identity. Event-level independence cannot be established because persistent event IDs are unavailable. | PASS |
| 3 | How were 34 source labels mapped to nine classes? | Extracted repository taxonomy and source/clean supports for Rare-Class and Natural protocols. | `ORIGINAL_34_TO_9_LABEL_MAPPING.md`; `original_34_to_9_mapping.csv`. | All 34 raw labels are mapped by the existing code; actual supports are reported and Rare/Natural are kept separate. | PASS |
| 4 | Is 600 training examples too few? | Created nested clean n=600/1200/2400/4800 study for seeds 42/123/2026; fit preprocessing on each train subset; ran central model comparisons. | `SAMPLE_SIZE_600_1200_2400_4800_REPORT.md`; `results/supervisor_revision/sample_size_study/`. | Quantum Nyström Macro-F1 (mean±sample SD across 3 seeds) is 0.1805±0.0428, 0.1322±0.0537, 0.1962±0.0414, 0.1997±0.0332. No monotonic learning curve; sample size alone does not explain low utility. | PASS |
| 5 | Is the classical/quantum comparison fair? | Added validation-tuned PCA4 RBF-SVM vs PCA4 quantum Nyström-SVC; exact quantum SVC and PCA4/raw46 LightGBM are separate controls. | `FAIR_CLASSICAL_VS_QUANTUM_COMPARISON.md`; `FIVE_SEED_ROBUSTNESS_REPORT.md`. | Five-seed means: classical PCA4 RBF-SVM Macro-F1 0.2046, quantum Nyström PCA4 0.1697, exact quantum 0.1993, PCA4 LightGBM 0.5087, raw46 LightGBM 0.6683. Raw46 is a different feature budget. | PASS |
| 6 | Are three seeds sufficient? | Added seeds 31415 and 27182 for a five-seed 600-row matched central comparison; sample SD and t intervals reported. | `FIVE_SEED_ROBUSTNESS_REPORT.md`; clean data manifests and run results. | Five-seed central comparison is complete and descriptive, but newly added seeds were not run for the selected federated comparison or across every E1–E6 condition; the federated robustness evidence remains three seeds. | PARTIAL |
| 7 | Is E2 Seed 42 selected checkpoint reproducible? | Ran a separately allowlisted E2 Seed 42 checkpoint revalidation; saved every round state for both aggregation arms. | `E2_CHECKPOINT_REPRODUCIBILITY_FIX.md`; `results/supervisor_revision/e2_seed42_revalidation/`. | Both arms selected round 5; round transitions chain; selected/final hashes match; old and revalidation test metrics are exactly equal. Historical archive remains unchanged and still lacks its own round-5 selected artifact. | PASS |
| 8 | Is the manuscript too defensive? | Prepared a result-first narrative sequence with a compact limitations section. | `MANUSCRIPT_NARRATIVE_IMPROVEMENT_PLAN.md`. | Clearer story is feasible without deleting substantive limitations. Main V3 was deliberately left unchanged. | PASS |
| 9 | Is the title too long? | Recorded the advisor’s shorter Turkish title recommendation. | `MANUSCRIPT_NARRATIVE_IMPROVEMENT_PLAN.md`. | Recommendation: “Federatif IoT Saldırı Tespitinde Kuantum Çekirdek Yöntemlerinin Deneysel Değerlendirilmesi”. Not applied pending venue template. | PASS |
| 10 | What is the central scientific story? | Reorganized the proposed narrative around integration feasibility, matched classical comparison, sample-size response, federated evidence, and noise characterization. | `MANUSCRIPT_NARRATIVE_IMPROVEMENT_PLAN.md`; new study reports. | Evidence supports technical integration and controlled characterization; it does not support quantum superiority. Full five-seed federated extension is still open. | PARTIAL |

## Epsilon, Gaussian calibration, and utility

The E5 implementation takes target total epsilon and delta, composes the five-round target using basic composition, sets sensitivity upper bound `2C` with `C=1`, and calls the existing analytic Gaussian calibrator. It does not hand-code sigma values. The resulting sigma values are:

| Total target ε | Round ε | Round δ | Calibrated σ |
|---:|---:|---:|---:|
| 0.5 | 0.1 | 2e-6 | 69.3889211455 |
| 1 | 0.2 | 2e-6 | 36.4183752236 |
| 2 | 0.4 | 2e-6 | 19.0983909338 |
| 5 | 1.0 | 2e-6 | 8.1611864312 |

**No Gaussian calibration bug was found.** The earlier one-draw-per-cell means appeared to decline over epsilon, but a larger epsilon means less calibrated noise and does not mathematically force higher classifier Macro-F1. The requested actual per-round clipping and realized-noise norm record was not captured; synthetic unit tests are not a substitute for this production telemetry, so this advisor item is only partially closed. Across nine seed×noise-draw outputs per condition (3 seeds × 3 secure OS-backed realizations), Macro-F1 means were ε=.5: 0.0744, ε=1: 0.0697, ε=2: 0.0532, ε=5: 0.0677; Balanced Accuracy means were 0.1497, 0.1506, 0.1445, 0.1253. Neither curve is monotone. The repeat-level variability and seed pairing are detailed in `E5_EPSILON_NOISE_AUDIT.md`. Repeated draws use the same data seeds and are not independent datasets. These experiments do not establish end-to-end DP, DP-SGD, secure aggregation, record-level DP, or absence of privacy leakage.

The privacy-minimizing output contract omits client-specific pre/post-clipping norms, clipping factors, noise vectors/norms and secure RNG state. Thus clipping activation percentage and realized noise norms remain **NOT MEASURED** in the production runs. Mechanism order and dispatch are verified from code and metadata; synthetic tests exercise the clipping operation. The advisor’s requested telemetry would require a separately approved, access-restricted audit design and additional isolated noisy runs before it can be reported.

## Data split and label construction

The three source CSV partitions contain the expected 5,491,971 train, 1,176,851 validation, and 1,176,851 test rows. The source audit found exact canonical feature-vector overlap counts of 57,744 train-validation, 57,847 train-test, and 12,422 validation-test groups; identical features with conflicting labels were not observed. Duplicate excess rows within source files were 134,565 train, 6,297 validation and 6,384 test. The clean protocol applies source ownership priority `test > validation > train`, removes exact duplicate feature identity from other owners, and samples without replacement. Revalidated clean sampled train/validation/test artifacts have zero cross-split overlap and pass duplicate/split checks. Train-only RobustScaler/PCA4/MinMax preprocessing is fit on train and only transformed on validation/test. Since no persistent flow/event identifiers exist, event-level independence remains unverified; source-level exact feature overlap must not be described as absent.

The existing `LABEL_TAXONOMY` code maps all 34 verified raw labels into Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce and Malware. The full mapping and actual per-split supports are in the CSV/Markdown mapping outputs. Rare-Class quota sampling is not natural attack prevalence; Natural prior Seed 42 is shown separately.

## Sample-size and fair-model findings

The three existing seeds use the E1 train-row identity set exactly at n=600; each larger train subset is nested. Validation/test identities remain constant within seed, all splits are disjoint, and all 20 sample artifacts passed independent SHA-256/size checks. Training support by nine mapped classes is in the sample-size report. The data build was performed only in the new supervisor area; an initial interrupted/failed build attempt left a scratch SQLite file in its isolated attempt directory, and it was not used as a result. A later isolated attempt completed and was independently verified.

At the 600-row five-seed baseline, the matched validation-tuned PCA4 classical RBF-SVM mean Macro-F1 was 0.2046 (sample SD 0.0479), compared with 0.1697 (0.0340) for quantum Nyström-SVC and 0.1993 (0.0432) for exact quantum-kernel SVC. The five-seed descriptive 95% t intervals use df=4; they are not evidence of generalization to independent datasets. Across the five seeds the PCA4 LightGBM fixed-config control averaged Macro-F1 0.5087, while raw46 LightGBM averaged 0.6683; raw46 has a larger feature budget and is not the matched primary comparison. Existing E1 PCA4 scores are separately listed in the fair-comparison report and remain unchanged; the new validation-tuned SVM and fixed 180-tree LightGBM protocol is not substituted for the historical E1 protocol.

Exact precomputed quantum-kernel SVC was limited to n=600/1200 due kernel storage and fitting cost; n=2400/4800 use the distinct Nyström quantum model. The all-size three-seed Nyström means do not improve monotonically with n. A selected federated seed expansion was not run; existing E2/E3 results remain three-seed descriptive evidence.

## E2 Seed 42 checkpoint result

The old Attempt02 archive chose round 5 but only had round 2 and 4 checkpoint files; no selected round-5 artifact or selected/final state hashes existed. Its test metric arithmetic remained valid. In the isolated revalidation, both `fed_sample` and `fed_class_noise` saved checkpoint rounds 1–5, selected round 5, and validated selected/final state equality. Checkpoint file SHA-256 is `6bdb1c0055d3d3d384a2969319567476422592f7cb4dd9c07489a8b7e0c79a58` (`fed_sample`) and `ec136dce97ecbff588523ea147055b12e5005ceb45035d37485e6fdf5c15156f` (`fed_class_noise`). The revalidation’s aggregate test metrics match the old archive exactly: `fed_sample` Macro-F1 0.094912 / BA 0.230625, `fed_class_noise` 0.094484 / 0.230368; accuracy and weighted-F1 also match exactly. This adds reproducibility evidence for the revalidation without repairing or altering the historical folder.

## Tests, code changes, and protected materials

Focused tests completed earlier in this task: E5 **102 passed** and E2 **27 passed**. Full regression after the changes: **387 passed, 2 warnings** in 48.15 seconds. Both warnings are the existing sklearn `y_pred contains classes not in y_true` convention tests; no failures occurred. Both custom supervisor scripts passed `py_compile`.

Code files changed: `src/clean_e5_runner.py`, `tests/test_clean_e5_runner.py`, `src/clean_e2_runner.py`, `tests/test_clean_e2_runner.py`; new isolated data/model-study scripts are under `SUPERVISOR_REVISION/`. The project directory has no `.git` metadata and `git diff` cannot run in this workspace (`git` resolves to a different configured directory), so a Git diff artifact could not be generated; changes are enumerated here and tested. The V3 manuscript hash was rechecked and remains `91988234a781606b4ea57825c752ebd0e27bb8c9f3ea0daca0a9abc6e389f44d`. Original/V1/V2 manuscript hashes also match their recorded values. Existing E1–E6 result directories were not written by this task.

## Recommended research narrative

Present the work as a controlled software implementation and empirical characterization of a fixed four-qubit quantum-kernel IDS pipeline inside a federated framework. Lead with the matched PCA4 classical RBF-SVM comparison, then sample-size response and class-wise limitations. Report federated aggregation, client-update perturbation and analytic measurement-readout studies as separate questions. The current evidence indicates the tested quantum models do not outperform the tested classical models, and adding training examples does not produce a monotone improvement in this setup. Avoid first-ever, quantum-advantage, federated-superiority, hardware-robustness, or end-to-end DP claims.

Suggested title (not applied): **Federatif IoT Saldırı Tespitinde Kuantum Çekirdek Yöntemlerinin Deneysel Değerlendirilmesi**.

## Remaining advisor-facing gaps

- The added seeds 31415 and 27182 currently cover the 600-row central model comparison, not a full E1–E6 or federated matrix; a five-seed selected E2 federated comparison remains unrun.
- No new matched five-seed federated run was executed; E2/E3 remain the existing three-seed results.
- Exact quantum SVC was not run at 2400/4800; Nyström is a separate approximation and fills those sample sizes.
- Clipping activation percentage and realized Gaussian norm are NOT MEASURED due the intentionally restricted artifact policy.
- Source event-level independence cannot be established without event identifiers.
- Venue-specific formatting remains pending the advisor’s template; no paper formatting was performed.
- Git diff could not be produced because this working directory has no `.git` repository metadata.

## Next step

Before claiming the full advisor checklist is closed, decide whether to approve an access-restricted telemetry plan for per-round clipping/noise norms and run the selected E2 federated comparison for seeds 31415/27182. Then send the completed evidence package to the advisor. Keep the V3 manuscript unchanged until the advisor returns the target template.
