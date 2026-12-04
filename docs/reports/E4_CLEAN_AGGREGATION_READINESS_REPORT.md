# E4 Clean Aggregation Comparison — Scientific Scope and Readiness

**Karar: NOT REQUIRED / DEFER** for the minimum clean revalidation scope. No E4 runner, configuration, test, dry-run, or model training was started. The existing clean E3 results already cover the core matched comparison between sample-weighted aggregation and the combined class-coverage/kernel-quality rule across the six E4-overlapping seed–alpha conditions. E4's additional Uniform, FedProx, and coordinate-wise-median claims remain supported only by historical experiments. They must be labeled as historical/exploratory or excluded/narrowed if the manuscript is presented as clean-data validation. A new clean E4 would be required only if those method-specific findings are to be presented as clean evidence.

## 1. Scope and sources examined

This was a read-only scope and implementation review. Sources examined:

- `PAPER/QFL_IDS_SUBMISSION_FINAL.md`, especially §§2.2, 3.7, 4.3–4.6, 5.4, 6.8, 7.3–7.4, and 8.
- `QFL_IDS_E2_E9_SCIENTIFIC_VALIDATION_PLAN.md`.
- `E2_CLEAN_RARE_THREE_SEED_COMPARISON.md`.
- `E3_CLEAN_NONIID_THREE_SEED_FOUR_ALPHA_RESULTS_REPORT.md` and the six E3 clean run folders at seeds 42/123/2026 and alpha .1/1.0.
- `E3_CLEAN_NONIID_READINESS_REPORT.md`.
- `src/federation.py`, `src/clean_e3_runner.py`, `src/experiments.py`, `scripts/run_e4_aggregation_pilot.py`, and `scripts/run_e4_aggregation_multiseed.py`.
- Historical E4 manifests and results under `results/e4_aggregation_pilot_seed42_20261020/` and `results/e4_aggregation_multiseed_seed42_123_2026_20261020/`.
- E9 manifest and report under `results/e9_ablation_quality_weight_multiseed_20261021/`.

No manuscript, result, configuration, or source file was changed except this readiness report.

## 2. Manuscript claims and scientific necessity

The manuscript reports the five-way E4 comparison in §5.4 and Table 12: FedAvg, kernel-quality weighting, uniform averaging, FedProx, and coordinate-wise median at alpha .1 and 1.0 over three seeds. The associated discussion claims that quality weighting had no consistent gain, FedProx remained close to FedAvg, Uniform's alpha-1 result was seed-dependent, and coordinate-wise median sometimes collapsed predictions. The manuscript correctly states that no Byzantine attack was run and that the median result is not evidence of Byzantine resilience.

E3 Clean now supplies three-seed results for `fed_sample` and `fed_class_noise` at alpha .1 and 1.0, as well as two other alpha values. This covers the core aggregation question—whether the tested combined quality-aware weighting improves upon sample weighting—under matched clean data and partitions. E3 found no consistent advantage. The main research question on aggregation choice can therefore be addressed with a narrower, clean-supported comparison, provided claims are restricted to these two strategies and the tested protocol.

The additional E4 claims about Uniform, FedProx, and coordinate-wise median are not needed to establish the narrower E3 finding. They do add breadth, but do not change the central conclusion that no general aggregation superiority has been established. E4 is consequently **not a prerequisite for the minimum clean validation package**. It becomes conditionally necessary if the manuscript retains its five-method results as evidence from the clean revalidation rather than explicitly identifying them as historical results.

| Manuscript item | Existing evidence | Cleanly verified? | Scope decision |
|---|---|---:|---|
| E4 Table 12, five methods × two alpha values | Historical E4 three-seed summary | No | Do not present as clean evidence. Retain only with explicit historical/exploratory labeling, or omit/narrow if the paper claims clean validation. |
| FedAvg vs combined quality-aware weighting | E3 Clean, three seeds, alpha .1/.5/1/10 | Yes, for E3's specified protocol | Sufficient for a bounded aggregation comparison; no consistent quality-weighting gain. |
| Uniform vs FedAvg | Historical E4 only | No | Optional breadth; defer unless its specific result is central to the intended paper. |
| FedProx vs FedAvg | Historical E4 only; validation-selected μ | No | Optional, and not a pure aggregation-weight comparison because the local objective changes. |
| Coordinate-wise median vs FedAvg | Historical E4 only | No | Optional candidate-rule comparison; no Byzantine-resilience inference. |
| Narrow E9 quality-only ablation | Historical E9 | No | Distinct from E3 combined class-and-quality rule; keep historical or omit/narrow its claim. |

## 3. Historical E4 protocol and implementation mapping

The historical E4 multiseed manifest records seeds 42, 123, and 2026; alpha .1 and 1.0; 600/1,000/5,000 split sizes; three clients; rank-16 Nyström; kernel subsample 64; learning rate .20; three local epochs; five rounds; regularization .20; and SGD/Crammer–Singer in the runner. It uses `configs/academic_rare_class.yaml`, historical sampled split files, and historical fixed split/kernel-map artifacts. FedProx candidates were μ ∈ {.01, .1, 1.0}, selected on validation Macro-F1. Validation checkpoint ties preferred the earlier round, and test mapping/evaluation occurred after candidate selection. All three clients participated each round.

| E4 label | Actual implementation | What changes | Important interpretation |
|---|---|---|---|
| FedAvg / sample-weighted | Strategy `fed_sample`; `compute_aggregation_weights` in `src/federation.py:1271` gives weights proportional to client sample count; server update is a weighted mean in `FedQKSVMServer.aggregate` at line 1681. | Server update weights only. | Exact baseline counterpart in E3 Clean is `fed_sample`, conditional on matching the rest of the protocol. |
| Kernel-quality weighting | Historical runner dispatches `fed_class_noise`; weights are proportional to sample count × class coverage^0.5 × kernel-quality^0.5. | Server update weights. | E3 Clean `fed_class_noise` uses the same combined rule and .5 exponents. This is not E9's isolated quality-only rule. |
| Uniform | Strategy `uniform`; normalized weights are 1/K. | Server update weights only. | Implemented strategy; its historical utility varied by seed and alpha. |
| FedProx | Historical runner uses the `fed_sample` server rule but passes μ into the client. `_proximal_gradient` at `src/federation.py:1454` adds the gradient of μ/2‖θ−θ_global‖². μ is selected from {.01,.1,1.0} on validation. | Local optimization objective and therefore local updates, in addition to the sample-weighted server aggregation. | Not an aggregation-weight-only contrast. A clean comparison requires the same validation-only μ-selection procedure and records all candidate fits. |
| Coordinate-wise median | `coordinate_median` in `src/federation.py:1437` takes the coordinate-wise median of stacked client coefficient/bias deltas; requires at least three finite same-shaped updates. | Server update combination rule. | It is an aggregation candidate, not a Byzantine-robustness guarantee. No adversarial or Byzantine updates were tested. |

The functions and labels are not interchangeable merely because their names sound similar. E4's `kernel_quality` arm corresponds to the combined `fed_class_noise` formula, with the recorded class and quality exponents. `fed_noise`/`fed_class_noise_aware`, which consume a separate noise-quality diagnostic, are different strategies and were not the historical E4 kernel-quality rule.

## 4. E3 Clean reusability for the six overlapping conditions

The proposed clean E4 grid (seeds 42, 123, 2026 × alpha .1 and 1.0) is already contained in E3 Clean. The corresponding E3 artifacts use the clean rare-class NPZ samples, train-only preprocessing and the E1-matched preprocessing object, four PCA components, the fixed four-qubit kernel, synthetic landmarks, rank 16, three clients, class-wise Dirichlet partitioning, SGD, Crammer–Singer, learning rate .20, regularization .20, three local epochs, five maximum rounds, and fixed-nine-class validation Macro-F1 selection with validation BA and earlier-round tie-breaks. E3 records test-after-selection, per-condition partition fingerprints, map and initialization fingerprints, and results for both methods.

| Equivalence check for the proposed clean E4 | E3 Clean evidence | Assessment |
|---|---|---|
| Same clean train/validation/test artifacts | E3 run manifests name the seed-specific clean artifacts and record their SHA-256 fingerprints. | Match for an E4 clean analysis that adopts the E3 protocol; not a match to historical E4 inputs. |
| Same preprocessing and feature identity | E3 uses the seed-specific E1 train-fitted preprocessing hash and 46→4 representation. | Match within the clean protocol. |
| Same alpha partition algorithm and seed policy | Both E3 Clean and historical E4 call class-wise `dirichlet_partition` with the seed and alpha. | Algorithm aligns. Historical E4 partition indices are on historical data rows and are not clean E3 partitions. For clean E4, reuse the E3 partition fingerprint exactly. |
| Same quantum kernel, landmarks and Nyström map | E3 manifests record fixed-kernel, synthetic-landmark, rank-16 map provenance. | Match for reuse of E3 outputs; historical E4 used its older hard-coded map hashes and old features. |
| Same optimizer, objective, budget and checkpoint rule for FedAvg/quality | E3's two arms both use SGD, the same client objective and budgets, differing only in aggregation strategy; E4's FedAvg/kernel-quality arms use μ=0. | Match for these two arms, assuming the clean E4 protocol is explicitly fixed to the E3 runner configuration. |
| Same exact aggregation formula | E3 `fed_sample` maps to historical FedAvg; E3 `fed_class_noise` maps to historical combined sample×class-coverage^0.5×kernel-quality^0.5. | Match for these two methods. |
| Same partition/data/map/init within each comparison | E3's paired method provenance records matching partition, landmark, Nyström-transform and initial-state fingerprints. | Match; use the already completed E3 results read-only. |
| Same metrics/class order/checkpoint policy | E3 uses fixed nine-class Macro-F1 and validation-only selection; labels and tie-breaks are recorded. | Match for the two comparable arms. |

Therefore, **12 of the 30 final method-condition result slots** in a hypothetical six-condition, five-method clean E4 matrix already exist in E3 Clean: FedAvg and combined kernel-quality weighting at six seed-alpha cells. These E3 outputs may be referenced read-only as matched arms only if the clean E4 comparison adopts the E3 protocol without changing any of the conditions above. They must not be described as historical E4 runs or as evidence from the old E4 split.

The historical E4 summaries themselves cannot be reused as clean validation: their manifest points to `results/e2_multiseed_aggregation_seed42_123_2026_20261020/seed_{seed}/sampled_splits.npz`, and the runner loads those historical split and fixed-map artifacts. Similar sample counts or matching partition sizes do not establish matching clean sample identities, preprocessing, or kernel-map fingerprints.

## 5. Relationship to E9 and avoiding duplicate experiments

E4's kernel-quality arm uses both class coverage and kernel quality, with exponents 0.5. E9 instead isolates the quality multiplier: `class_exp=0.0`, `quality_exp=0.5`, so the comparison is `n_k` versus `n_k q_k^0.5`. E9 holds its historical split, partition, map and initialization fixed within seed. This is a different intervention and hypothesis from E4's combined `n_k × coverage_k^0.5 × q_k^0.5` method. The E3 clean arm is the combined method, not a replacement for E9's isolated-quality contrast.

E4 and E9 have partial overlap through the sample-weighted reference and the use of a kernel-quality factor, but they are not duplicate experiments. E3 already supplies a clean multi-seed comparison of the full combined quality/class-coverage rule against sample weighting. Running E4 solely to repeat those two arms would be redundant. A future clean E4, if required, should add only Uniform, FedProx, and coordinate-wise median while linking the existing E3 outputs as matched FedAvg/combined-quality references. It must not relabel E3's combined rule as E9's isolated quality ablation.

## 6. Minimum clean experiment requirements if E4 scope is retained

If the manuscript needs clean evidence for the full five-method comparison, the minimum proposed grid remains seeds 42/123/2026 × alpha .1/1.0, with the E3 clean samples, preprocessing, partitions, kernel map, optimizer, schedule, class order and checkpoint rule fixed. The existing E3 arms are reusable as above. New result slots would be Uniform, FedProx, and coordinate-wise median for six conditions each (18 final method-condition outputs).

FedProx's validation selection among three μ candidates means at least 18 candidate training fits (three μ values × six conditions) are needed to select the six reportable FedProx outcomes. Uniform and coordinate median add six fits each. Thus the estimated **new training-fit count is 30**, not 18, if all three μ candidates are retained as in historical E4. This is a count derived from the protocol, not a runtime estimate. No new runtime measurement was made. The three candidate μ models must be selected on validation only; test metrics must not participate in choosing μ or a checkpoint.

No attack simulation is included in the minimum E4 grid. Coordinate median may only be described as coordinate-wise median aggregation. Calling it Byzantine-robust would require a separate, prespecified malicious-update threat model and attack evaluation; that is outside the present E4 scope and must not be inferred from median aggregation alone.

## 7. Why E4 is deferred for the current minimum clean scope

E3 Clean now provides a controlled three-seed/four-alpha study of realized Non-IID partitioning and a paired comparison of sample weighting against the combined quality-aware rule. This directly answers the core, bounded question of whether the implemented quality-aware weighting consistently improves over sample weighting. It does not: the paired differences vary in sign by condition. E3 can support that finding without adding another experiment.

The unique E4 methods answer secondary questions about equal weighting, proximal local optimization, and coordinate-wise median updates. Those questions are scientifically useful but are not necessary for the narrow current aggregation conclusion. Their historical results can remain in the research archive, but a manuscript that treats them as part of the clean result set must either (a) label them explicitly as historical/exploratory with their older split provenance, or (b) run the additional clean comparisons described above. This readiness task does not revise the manuscript.

**Decision:** `NOT REQUIRED / DEFER` for the minimum clean validation scope. **Conditional status:** required if clean, current-protocol claims about Uniform, FedProx, or coordinate-wise median are retained. No automatic claim that the full Table 12 is cleanly verified is warranted.

## 8. Runner, tests, dry-run and readiness status

Because E4 was judged not required for the minimum clean scope, the conditional implementation phase was not entered.

| Item | Status | Reason |
|---|---|---|
| New E4 clean runner/config | NOT CREATED | Explicit stop condition for a NOT REQUIRED / DEFER finding. |
| E4-specific regression tests | NOT RUN / NOT ADDED | No new E4 execution code was introduced. Existing E3/E4 code was inspected read-only. |
| Full regression suite | NOT RUN | Not necessary to make a scope decision; no code changed. |
| Six E4 seed-alpha dry-runs | NOT RUN | No E4 runner/config was created; this report does not mark any dry-run as passing. |
| E3 result reuse audit | PASS for the two matched arms | E3's six overlapping clean conditions have the required methods and per-run provenance. Historical E4 artifacts are not clean-reusable. |
| E4 execution readiness | NOT READY / DEFERRED | No clean runner, allowlist, output policy, or method-specific preflight was created. |

There is no verified E4 `--execute` command. No execute command should be run from the historical E4 scripts for clean validation: they target historical split/map artifacts and fixed output paths. A future E4 task would need a separate clean allowlist/output scheme, immutable selected-checkpoint files with hashes, state/provenance linkage, and dry-run tests before any training.

## 9. E4–E9 overlap and conclusions

| Experiment | Distinct question | Overlap | Clean evidence status |
|---|---|---|---|
| E3 | Dirichlet alpha / realized heterogeneity and `fed_sample` vs combined class-quality weighting | Supplies matched clean results for two E4 arms at all E4 alpha/seed intersections. | Completed 12/12 conditions. |
| E4 | Uniform, FedProx and coordinate median alongside FedAvg and combined quality rule | Broader strategy comparison; FedProx changes local objective. | Historical only; unique methods not cleanly revalidated. |
| E9 | Isolated effect of kernel-quality multiplier with class-coverage exponent fixed to zero | Shares sample-weighted reference and quality feature, but tests a different formula and narrower hypothesis. | Historical only; not supplied by E3's combined class-quality arm. |

Historical E4 reported high seed variability, method-dependent outcomes, and prediction collapse for coordinate median in some alpha-.1 seeds. These are exploratory historical observations only. The historical comparison included no Byzantine updates, so it provides no attack-resilience evidence. E3's clean results do not confirm or refute the unique Uniform/FedProx/median outcomes.

## 10. Remaining scientific limitations

- The clean E3/E4-reusable experiments use a rare-class quota sample from a single CICIoT2023 source pool; it is not natural attack prevalence.
- Three seeds are repeated samples from the same source pool, not independent datasets; they do not establish statistical significance.
- Minority test supports are low, especially Malware and BruteForce; class-specific conclusions remain uncertain.
- The E3 clean results are software simulation in one process. Communication-byte accounting is not a network measurement.
- `locality` is neither end-to-end Differential Privacy nor secure aggregation.
- Kernel-quality is a structural heuristic, not calibrated update utility or physical noise measurement.
- FedProx is a different local optimization objective, and median is not a security guarantee.
- No clean evidence from this decision covers the historical E4-only Uniform, FedProx, or median findings.

## 11. Recommended next step

For the current minimum clean study, **defer E4 and keep its five-way table/results clearly marked as historical or narrow the paper's clean-supported aggregation claims to E3's two matched methods**. Do not run a clean E4 merely to recompute the already completed E3 arms.

If a later manuscript decision explicitly requires clean evidence for Uniform, FedProx, and coordinate median, first approve that expanded scope; then create an isolated E4 clean runner that reuses the six E3 FedAvg/combined-quality result pairs read-only, adds only the unique methods, and includes the full validation-only FedProx μ grid. A future first pilot could be seed 42, alpha 1.0, but no command is validated by this report.

**Final status: NOT REQUIRED / DEFER for the current minimum clean validation; no E4 run is READY or authorized by this report.**
