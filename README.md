# QFLIDS — Fixed Quantum Fidelity Kernels, Nyström Features and Federated Learning for Multi-Class IoT Intrusion Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Dataset: CICIoT2023](https://img.shields.io/badge/Dataset-CICIoT2023-blue.svg)](https://www.unb.ca/cic/datasets/iotdataset-2023.html)

This repository contains the code, configurations, clean experiment records and supplementary analyses for the study

> İ. Akdi, M. A. Yalçınkaya, M. Işık. *An experimental evaluation of quantum kernel methods for federated IoT intrusion detection* (manuscript in preparation for *Engineering Perspective*). Kırşehir Ahi Evran University.

The study characterises a software pipeline that combines a **fixed 4-qubit quantum fidelity kernel**, a **rank-16 Nyström feature map** and a **simulated federated linear classifier** on the **CICIoT2023** benchmark, under nine fixed attack classes. It is a controlled empirical characterisation: it does **not** claim quantum advantage, end-to-end differential privacy, or hardware robustness (see [Scope and limitations](#scope-and-limitations)).

---

## Contents

| Path | What it is |
|---|---|
| `src/` | Library code: data pipeline and train-only preprocessing (`data_pipeline.py`), fixed fidelity kernel (`quantum_kernel.py`), federated client/server, Nyström map and aggregation rules (`federation.py`), clean experiment runners (`clean_e1_runner.py` … `clean_e6_runner.py`), metrics. |
| `scripts/` | CLI entry points. `run_clean_e*.py` run the clean experiments; `build_clean_data_protocol.py` builds the leakage-controlled samples. Other scripts are earlier diagnostic tools kept for traceability. |
| `configs/` | YAML configurations. Clean runs use `academic_rare_class_clean.yaml`, `academic_natural_clean.yaml`, `e2_clean_*`, `e3_clean_noniid_reference.yaml`, `e5_clean_rare_alpha1_reference.yaml`, `e6_clean_rare_readout_reference.yaml`. |
| `tests/` | Pytest suite for the clean runners, data protocol and aggregation logic. |
| `results/clean_data_validation/` | Sampled clean splits (NPZ) for Rare-Class and Natural protocols (seeds 42, 123, 2026), overlap and duplicate audits. |
| `results/clean_revalidation/` | Run manifests, metrics, per-class reports and confusion matrices for the clean E1, E2, E3, E5 and E6 runs (kernel matrices and model checkpoints are not included; see [Artefact availability](#artefact-availability)). |
| `results/supervisor_extended_validation/` and `SUPERVISOR_EXTENDED_VALIDATION/` | 20-seed extension (central models at N = 600–4,800 and federated E2), batch manifests, runner and report scripts, technical diagnosis of the 10k–50k attempts. |
| `SUPERVISOR_REVISION/` | Supervisor-requested checks: label mapping (34 → 9), split/leakage audit, sample-size study, E5 mechanism verification. |
| `results/ablation_review_20261130/` | Section 4.7 ablations (PCA dimension, kernel bandwidth, Nyström rank and landmark source, central linear reference) and the federated optimisation-budget runs for E2 and E3 (`fed_budget*.py`, `ablation_E_*.csv`). |
| `docs/reports/` | Experiment reports for the clean protocol (preflight, readiness, results and comparison reports for E1–E6). |
| Root `run_*.py`, `adim*.py`, `test_adim*.py` | Earlier (pre-clean-protocol) entry points kept for history; the reported results come from the clean runners above. |

## Installation

Python 3.10 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt   # exact versions used: requirements-lock.txt
```

`environment.yml` provides the equivalent conda environment.

## Data

The raw data is the public **CICIoT2023** dataset from the Canadian Institute for Cybersecurity, University of New Brunswick (<https://www.unb.ca/cic/datasets/iotdataset-2023.html>). The raw CSV files are **not** redistributed here; download them from the provider and cite:

> Neto, E. C. P., Dadkhah, S., Ferreira, R., Zohourian, A., Lu, R., & Ghorbani, A. A. (2023). CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT environment. *Sensors, 23*(13), 5941. https://doi.org/10.3390/s23135941

The small sampled splits used in the paper (Rare-Class 600/1,000/5,000 rows per seed, Natural seed 42) are included under `results/clean_data_validation/` so that the clean experiments and ablations can be checked without the full dataset. They are derived from CICIoT2023 and remain subject to the original dataset's terms of use.

The 34 raw labels are mapped to 9 fixed classes (Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware); see `SUPERVISOR_REVISION/original_34_to_9_mapping.csv`.

## Reproducing the experiments

Every clean runner validates source fingerprints, schemas, class supports and zero cross-split overlap before running, refuses to overwrite an existing output directory, and supports `--dry-run` (validation only) and `--execute`.

**Note.** The clean runners are fail-closed by design: the E2/E3/E5/E6 runners only accept the pinned output paths of the recorded runs and refuse to re-execute completed reference seeds, and the recorded manifests store Windows-style paths (the runs were executed on Windows). The commands below therefore document how the recorded outputs were produced; on a fresh checkout they will stop at preflight. To re-run the federated pipeline independently, use the verification drivers in `results/ablation_review_20261130/` (`fed_budget.py` for E2, `fed_budget_e3.py` for E3), which call the same library functions and reproduce the recorded E2 and E3 test results exactly with the recorded budget (see [Ablations](#ablations-section-47)).

```bash
# E1 – central baselines (11 models), Rare-Class seed 42
python scripts/run_clean_e1_pilot.py --config configs/academic_rare_class_clean.yaml \
    --seed 42 --output results/clean_revalidation/my_e1_seed42 --execute

# E2 – shared Nyström map, central SVC and two federated aggregation arms
python scripts/run_clean_e2_pilot.py --config configs/e2_clean_rare_seed42_reference_v2.yaml \
    --seed 42 --output results/clean_revalidation/my_e2_seed42 --execute

# E3 – Dirichlet non-IID partitions
python scripts/run_clean_e3.py --config configs/e3_clean_noniid_reference.yaml \
    --seed 42 --alpha 1.0 --output results/clean_revalidation/my_e3_seed42_a1 --execute

# E5 – client-update clipping and analytic Gaussian noise (see --help for condition names)
python scripts/run_clean_e5.py --help

# E6 – analytic readout bit-flip channel (see --help for condition names)
python scripts/run_clean_e6.py --help
```

Run `python <script> --help` for all options. The 20-seed extension is driven by the scripts in `SUPERVISOR_EXTENDED_VALIDATION/` (`model_cell_runner.py`, `run_central_small_batch.py`, `run_e2_extended_federated.py`, `build_final_reports.py`).

### Ablations (Section 4.7)

```bash
cd results/ablation_review_20261130
python validate.py   # reproduces recorded E1 QKSVM (0.1255/0.2404/0.2312) and E2 central Nyström-SVC results
python run_abl.py    # PCA dimension k ∈ {4,6,8} × angle scale c → ablation_A.csv
python run_abl2.py   # larger angle scales → ablation_A2.csv
python run_abl3.py   # Nyström rank and landmark source → ablation_B.csv
python run_abl4.py   # central Weston–Watkins squared-hinge GD reference → ablation_D.csv
cd ../..
# Federated optimisation budget (project library; default arguments reproduce the recorded runs exactly)
python results/ablation_review_20261130/fed_budget.py --seed 42 --agg fed_sample --out e2_s42.json
python results/ablation_review_20261130/fed_budget_e3.py --seed 42 --alpha 1 --agg fed_sample --out e3_s42.json
python results/ablation_review_20261130/fed_budget.py --seed 42 --agg fed_sample --rounds 20 --local-steps 15 \
    --lr 1.0 --reg 0.0 --subsample 64 --out e2_s42_tuned.json
```

These scripts re-implement the project's feature map, preprocessing and Nyström rule with NumPy statevectors and use the sampled splits in `results/clean_revalidation/e1_rare_seed*/data/`. `validate.py` checks that they reproduce the recorded results exactly before the ablations are interpreted.

### Tests

```bash
pytest tests -q
```

## Method summary

- **Preprocessing (train-only):** drop constant columns → RobustScaler → PCA (4 components, `random_state=42`) → MinMax scaling to [0, π] with clipping.
- **Kernel:** U(x) = [RY encoding + ring IsingZZ(xᵢxᵢ₊₁)] × 2; K(x, z) = |⟨φ(x)|φ(z)⟩|², statevector simulation, no trainable circuit parameters.
- **Nyström:** m = 16 synthetic landmarks drawn uniformly from [0, π]⁴ per seed; eigenvalue threshold max(1e-10, 1e-8·λmax); T = Q_r(Λ_r + ρI)^(-1/2) with ρ = 1e-6 (E2/E3/E5) and T_s = Q_r Λ_r^(-1/2) Q_rᵀ (E6).
- **Federated simulation:** K = 3 clients in one process, up to 5 rounds × 3 full-batch steps, η = λ = 0.20, class-covering working sets of at most 64 rows per client, class-balanced Weston–Watkins-type squared-hinge loss (named `crammer_singer` in the code). Aggregation: sample-weighted (`fed_sample`) or class-coverage × kernel-quality weighted (`fed_class_noise`).
- **E5:** L2 clipping ζ = 1 and analytic Gaussian mechanism; total (ε, δ = 1e-5) split across 5 rounds by basic composition; privacy unit is one client's full local dataset (replacement adjacency).
- **E6:** symmetric analytic readout bit flips on the 4 measured bits, p ∈ {0, 0.001, 0.01, 0.05, 0.1}.
- **Model selection:** validation set only; the test set is evaluated once. Primary metric: fixed nine-class Macro-F1 (`zero_division=0`).

## Scope and limitations

- Seeds are repeated samples from the same CICIoT2023 pool, not independent datasets. CICIoT2023 has no persistent event identifier, so row-level overlap control does not prove event-level independence.
- Rare-Class quota sampling does not represent natural attack prevalence; Rare-Class and Natural results must not be pooled.
- Raw-46-feature tree models and PCA4 models have different feature budgets.
- Federation is a single-process simulation without network, device isolation or secure aggregation, and preprocessing was fitted centrally on the pooled training split. The main federated runs (E2, E3, E5) used an untuned 15-step budget; a validation-tuned 300-step budget is reported for E2 and E3 in Section 4.7 (E2 federated Macro-F1 0.250 vs. 0.181 for the central Nyström SVC), not for E5.
- E5 ε values are update-transfer accounting parameters under the stated assumptions, **not** an end-to-end differential privacy guarantee.
- E6 is an analytic readout model; it contains no finite-shot, gate noise or QPU experiments.
- The results do not demonstrate quantum advantage; under matched inputs the fixed quantum kernel performs on par with a classical RBF kernel, and the PCA4 representation is the main source of performance loss (Section 4.7).

## Artefact availability

| Artefact | Status |
|---|---|
| Clean E1–E6 manifests, metrics, per-class reports, confusion matrices | Included |
| Kernel matrices (`*.npy`) and model checkpoints | Not included (size); regenerated by the runners |
| E2 seed 42 selected round-5 checkpoint | Missing in the original archive; metrics were verified from recorded outputs |
| E2 seed 123 state digest | Missing in the original archive |
| 20-seed central results | Included. The exported `SUPERVISOR_EXTENDED_VALIDATION/central_per_seed_results.csv` shows `NOT_RUN` in every `status` field because `build_final_reports.py` writes that value as a default when a model record has no status key; the batch manifest (`results/supervisor_extended_validation/central_small_batch_attempt01/batch_manifest.json`) records 80/80 completed cells (14 reused by fingerprint match, 66 newly executed). Only exact quantum SVC at N = 2,400/4,800 was intentionally not run. |
| 10k seed-42 pilot | Incomplete; stopped before the first model result. See `SUPERVISOR_EXTENDED_VALIDATION/QFL_IDS_10K_50K_TECHNICAL_DIAGNOSIS.md`. |
| 25k / 50k training | Not run |
| E4 (additional aggregation rules) | Not part of the clean revalidation scope; see `docs/reports/E4_CLEAN_AGGREGATION_READINESS_REPORT.md` |

## Use of generative AI

Generative AI tools were used during preparation, as declared in the manuscript. In particular, the Section 4.7 ablation and optimisation-budget scripts in `results/ablation_review_20261130/` were written and executed with Anthropic Claude at the authors' request and under their supervision; they reproduce the recorded E1, E2 and E3 results exactly before any new result is reported.

## Citation

See `CITATION.cff`. Please also cite the CICIoT2023 dataset (above).

## License

Code: MIT License (see `LICENSE`). The sampled data files are derived from CICIoT2023 and follow the original dataset's terms.
