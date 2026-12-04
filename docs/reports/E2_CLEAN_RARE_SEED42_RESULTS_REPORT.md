# E2 Clean Rare-Class Seed 42 — Execution Report

## 1. Status

**FAILED before model training.** The requested execute command was invoked once after the required dry-run passed. The clean data loader completed train-only preprocessing and wrote data/preprocessing artifacts, but the runner stopped at its preprocessing-identity guard before generating Nyström landmarks, computing any quantum kernel, fitting the centralized SVC, or starting either federated aggregation arm. No automatic retry or code correction was performed.

The failure is not a model-performance result. No E2 Accuracy, Balanced Accuracy, Macro-F1, class-level prediction metrics, confusion matrix, selected round, communication cost, or model runtime was produced.

## 2. Pre-run validation

The immediately preceding dry-run returned `PREFLIGHT_VALIDATED_NOT_RUN` and confirmed:

- Seed 42; Rare-Class Clean; 600 train / 1,000 validation / 5,000 test rows.
- Clean NPZ SHA-256 values matched the E1 clean seed-42 run manifest.
- Clean manifest SHA-256 matched: `974ea39c0640e9700eb15677a4fee2625258ff5231ee4fb7e5b47ef5c129db0f`.
- Train/validation, train/test, and validation/test overlap were all zero.
- Test Malware support was 88.
- The output path did not exist and legacy cache use was disabled.
- Config SHA-256: `283e4f90112e2a3e5ce6be612b5a31339630e34d2aff6502d76427f75f034a55`.

The verified split artifact hashes were train `3b6adc3338258001fb06beb9bfbae319d4cc04097de3b711a0b4977dcfe6bacb`, validation `d1518519627f0ed22aad28ce6b5204510ef0184b718bf89e212fc4ea49d18f44`, and test `3c3b39575b187d05f4c3249c6898d3c0565f3062651091f50fda45739545db92`.

## 3. Failure and diagnosis

The runner raised:

```text
PreflightError: Train-fitted preprocessing artifact differs from clean E1 reference
```

The runner manifest expected E1 preprocessing SHA-256 `eeb9e61955c470e70157e6cb5c5920f3bbefe00c56da22c2f344e2fc2f4d1644`. The newly serialized E2 preprocessing artifact has SHA-256 `a4a087a98d43269b5fda746c4da97aae9e74e7db2b1a01c8c8422ae0415301df`.

Read-only inspection of the two serialized `GlobalPreprocessor` objects found a concrete configuration difference in the angle upper bound: E1 stores `3.14159265358979`, while the E2 clean YAML supplies `3.141592653589793` (the full-precision value of π). The `MinMaxScaler.feature_range` reflects the same difference. Both objects report 46 original features, the same eight removed constant columns, four PCA components, 600 fitted training samples, and random state 42. The byte-level identity guard therefore correctly failed closed. Although the differing bounds are numerically very close, this check did not establish identical transformed values; no performance impact can be inferred because model evaluation never occurred.

## 4. Methods and metrics

The intended comparison comprised `fed_sample`, `fed_class_noise`, and a centralized rank-16 Nyström SVC. None reached fitting or prediction. Consequently, there are no aggregation weights, federated round metrics, selected checkpoints, or class Recall values to report. No comparison with clean E1 QKSVM scores is possible from this failed E2 run. Historical E2 scores are not substituted for missing clean results.

## 5. Current artifact state

The output directory now exists and must be treated as a **failed-run archive**, not reused or overwritten. Its `run_manifest.json` records `status: FAILED`, the exception type/message, expected preprocessing hash, config and dataset fingerprints, split supports, and client partition metadata prepared in the run manifest. Files written before the guard include:

- `config_snapshot.yaml`
- `run_manifest.json` (`FAILED`)
- `data/preprocessor.pkl` (new E2 serialization; SHA-256 above)
- `data/label_mapping.json`
- `data/class_distribution_train.csv`
- `data/class_distribution_validation.csv`
- `data/class_distribution_test.csv`
- `data/dataset_stats.json`

No `results.json`, aggregation subdirectories, federated round logs, central model metrics, kernel matrices, or landmark artifacts were produced. Historic E1/E2 result folders and manuscript files were not targeted by this command.

## 6. Scientific limitations and next-step boundary

This attempt provides no clean E2 utility evidence and does not answer whether either aggregation method outperforms the other or the central control. The only confirmed issue is strict preprocessing artifact identity failing because the stored upper-bound values differ. A future attempt would require an explicitly reviewed resolution of the preprocessing-identity policy and a new, isolated output path; this report does not make that change or authorize another run.

The intended E2 protocol remains a three-client, class-stratified IID software simulation with rank-16 synthetic Nyström landmarks, kernel subsample 64, SGD learning rate 0.20, three local epochs, and up to five rounds. Central precomputed-kernel SVC and federated SGD optimize different objectives. The setup is not a physical distributed deployment, secure aggregation, differential privacy guarantee, or quantum-hardware experiment.
