# QFL_IDS — E1 Clean Runner Readiness Report

**Tarih:** 28 Ekim 2026  
**Kapsam:** Clean E1 rare-class seed-42 runner isolation, artifact validation, test ve non-training dry-run.  
**Çalıştırma durumu:** Gerçek E1 modeli eğitilmedi; E2–E9 başlatılmadı.

## 1. Sonuç

**E1 CLEAN PILOT: READY TO EXECUTE** — yalnızca aşağıda verilen açık `--execute` komutuyla. Seed-42 clean dry-run tamamlandı; kaynak ve sample fingerprint'leri, sınıf destekleri, split ayrıklığı, clean config seçimi ve yeni çıktı yolunun boş olduğu doğrulandı. Dry-run eğitim, PCA/scaler fit, kernel hesabı, çıktı dizini veya manifest oluşturmadı.

Bu karar yalnızca E1 rare-class clean seed-42 pilotunun kontrollü biçimde başlatılabilmesine ilişkindir. Model sonuçları henüz yoktur. Bu, E1'in bilimsel sonucu doğrulandı demek değildir; E2–E9 için izin değildir.

## 2. Değiştirilen ve oluşturulan dosyalar

- **Yeni:** `src/clean_e1_runner.py` — doğrulama, manifest ve açık yürütme akışı.
- **Yeni:** `scripts/run_clean_e1_pilot.py` — zorunlu config/seed/output ve mutually-exclusive `--dry-run` / `--execute` CLI.
- **Yeni:** `tests/test_clean_e1_runner.py` — koruma ve dry-run testleri.
- **Yeni:** `E1_CLEAN_RUNNER_READINESS_REPORT.md` — bu rapor.
- **Değiştirilmedi:** `scripts/run_rare_class_e1_pilot.py`, temiz/tarihî YAML dosyaları, eski E1 sonuç dizinleri, kaynak veriler ve akademik makale.

Yeni runner eski E1 script'ini değiştirmez. `src.baselines`, `src.metrics`, `src.data_pipeline.GlobalPreprocessor` ve `src.quantum_kernel` içindeki mevcut E1 model/ölçüm işlevlerini kullanır.

## 3. Config, seed ve clean artifact doğrulaması

Dry-run komutu:

```powershell
.\.venv-py310\Scripts\python.exe scripts/run_clean_e1_pilot.py --config configs/academic_rare_class_clean.yaml --seed 42 --output results/clean_revalidation/e1_rare_seed42 --dry-run
```

Config SHA-256: `af34dbcd9dccb96478b71326e4ca469f08882d7ff999eadd0ae6175f5a710cb1`.

Runner yalnızca `configs/academic_rare_class_clean.yaml`, `clean_protocol=rare_class` ve bu pilot için seed 42'yi kabul eder. Parametreler zorunludur; `--dry-run` ve `--execute` birbirini dışlar ve biri verilmelidir. Seed 42 dışında bir seed bu pilot runner'ında reddedilir.

Yüklenen artifact kökü `results/clean_data_validation/rare_class/seed_42/`:

| Split | Shape | Artifact SHA-256 | Feature+label sample SHA-256 | İçerik overlap |
|---|---:|---|---|---:|
| Train | 600 × 46 | `3b6adc3338258001fb06beb9bfbae319d4cc04097de3b711a0b4977dcfe6bacb` | `b733498ec6c063c4da0222a143087c17e750392f76930abd16d3edacdb7046a3` | train–validation 0; train–test 0 |
| Validation | 1,000 × 46 | `d1518519627f0ed22aad28ce6b5204510ef0184b718bf89e212fc4ea49d18f44` | `6f1252920cc20f63923660f8ed05da1649a3bf7a2f11437968794bf87ce365c2` | validation–test 0 |
| Test | 5,000 × 46 | `3c3b39575b187d05f4c3249c6898d3c0565f3062651091f50fda45739545db92` | `36757c9ef23cd3c1027c5677b7c596b2d91204cfc15efc9f2d16ff7b194d490c` | — |

NPZ içindeki canonical feature ID'ler yeniden hesaplandı; manifest ve artifact protokol/seed bilgileri, kaynak config fingerprint'i, ordered feature schema, raw-label/sample desteği ve split kimlikleri karşılaştırıldı. Kaynak CSV'ler yeniden SHA-256 ile tarandı; boyut ve fingerprint değerleri seed-42 clean manifestindeki kayıtlarla eşleşti:

- Train: `ede08dc57e57369fcf35a2b1ea81b81bad0a9a2ad91bc08eceb646bd89117b04`
- Validation: `b13775e87ef64c8dd66c910d4585323f99b1209f2508c75a0a0a8d584caf20d8`
- Test: `15aeb1f47a7bd3e3fc394d18d7b196b3640329abaae65d5220df4def6119bfc6`

Grouped class supports:

| Split | Benign | DDoS | DoS | Mirai | Recon | Spoofing | Web | BruteForce | Malware |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 10 | 356 | 64 | 30 | 50 | 20 | 50 | 10 | 10 |
| Validation | 20 | 546 | 94 | 60 | 100 | 40 | 100 | 20 | 20 |
| Test | 100 | 2,825 | 501 | 300 | 453 | 200 | 433 | 100 | 88 |

Malware test support is verified as **88**, below the requested quota of 100. Runner fails closed if the artifact/manifest/hash/support checks disagree. `validate_disjoint_splits` checks within-split duplicates, all three cross-split pairs and label conflicts. This is feature-content separation, not proof of event-level independence; the dataset has no persistent event identifier.

## 4. Cache and output isolation

The clean runner loads only the three explicitly addressed clean NPZ files and their seed manifest. It does not call the legacy CSV sampler, search/load historical `sampled_splits.npz`, load an old `preprocessor.pkl`, load historical kernel matrices or checkpoints, or resume an experiment cache. Clean preprocessor and all new kernels are created only in the new run directory during `--execute`.

Output is restricted to a new run-specific child of `results/clean_revalidation/`. Paths outside that root, the root itself, symlink-resolved escapes, and an already-existing output directory are rejected. The requested output currently does not exist. Dry-run verifies this path without creating it. On execution, the runner creates the directory exclusively and writes an isolated `RUNNING` manifest; normal completion changes it to `COMPLETED`, and caught execution errors write `FAILED`. Existing historical artifacts are untouched.

## 5. Models, preprocessing and methodological correspondence

The dry-run resolves the following 11-model list:

1. Logistic Regression
2. RBF-SVM
3. Random Forest
4. LightGBM
5. XGBoost
6. PCA4 Logistic Regression
7. PCA4 RBF-SVM
8. PCA4 Random Forest
9. PCA4 LightGBM
10. PCA4 XGBoost
11. Centralized QKSVM

LightGBM and XGBoost availability is checked before readiness is granted. Existing baseline function parameters remain unchanged. QKSVM and PCA4 RBF-SVM retain the historical validation-only C/class-weight grid (`C=[0.1,1,5,10,50]`, class weight balanced/none), ordered selection by validation Macro-F1, then Balanced Accuracy, then smaller C. Fixed E1 comparison remains C=5, class weight balanced. Classical baselines retain fixed parameters; they do not use test results for tuning.

The clean run loads the clean split arrays directly. `RobustScaler`, PCA(4), and the angle MinMax scaler are fit on train only; validation/test are transform-only. Train and validation kernels are computed first; validation selection freezes before the test kernel and any test-label evaluation. No Nyström transform is introduced. Macro-F1 uses the existing `sklearn.metrics.f1_score(average="macro", zero_division=0)` behavior; fixed category order is `Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware`.

**Differences from historical E1 are explicit:** the new run uses content-deduplicated clean samples, not the old independent sampling/cache; clean test Malware support is 88 instead of historical manifest support 89. The old runner's output/cache/config behavior is not carried forward. The historical E1 script invokes the fixed kernel implementation through `compute_kernel_matrix` defaults (four qubits) rather than passing the config's `kernel_type`/`n_layers`; the new runner preserves that operational kernel path and records the declared-but-not-passed YAML fields in its run manifest. Test evaluation is ordered after validation selection in the clean runner. No model parameter or model family was added.

## 6. Dry-run and test results

Actual clean dry-run exit code: **0**. It resolved the clean YAML and seed 42; rechecked the source and sample hashes; loaded the expected three NPZ files; found zero overlaps; showed the expected 11 models and output path; confirmed `output_exists=false`, `legacy_cache_used=false`, and `training_started=false`. No result manifest/output folder was created.

New focused tests: **10 passed**. They cover wrong config/seed, missing artifact, manifest/sample identity mismatch, legacy cache non-use, overlap rejection, existing/out-of-root output, dry-run without training/output, and mandatory exclusive run mode.

Full regression command:

```powershell
.\.venv-py310\Scripts\python.exe -m pytest tests -q
```

Result: **179 passed, 1 warning in 66.67 s**. The warning is the existing scikit-learn case where predictions contain a class absent from `y_true`; no test failed.

## 7. PASS / PARTIAL / FAIL

| Durum | Sayı | Değerlendirme |
|---|---:|---|
| PASS | 12 | Config/seed gating, artifact and source fingerprints, dimensions/schema, sample IDs/fingerprints, class supports, label mapping, all split overlaps, train-only preprocessing path, validation/test order, cache/output isolation, 11-model resolution, focused and full tests/dry-run. |
| PARTIAL | 1 | Actual model execution is intentionally not exercised in this phase; `RUNNING`/`COMPLETED`/`FAILED` transitions are implemented but no E1 run manifest/results exist yet. |
| FAIL | 0 | No preflight or test blocker remains for the stated seed-42 clean pilot. |

## 8. Safe execution command and stop condition

The validated command shape for the explicitly approved E1 rare-class seed-42 run is:

```powershell
.\.venv-py310\Scripts\python.exe scripts/run_clean_e1_pilot.py --config configs/academic_rare_class_clean.yaml --seed 42 --output results/clean_revalidation/e1_rare_seed42 --execute
```

**This command starts model training and was not run.** It is shown so the user can authorize/use the concrete isolated command in the next step. Without `--execute`, the runner cannot enter the model path; `--dry-run` is non-training only. The pilot is ready for that explicit execution, and work stops here.

## Evidence files

- `E1_CLEAN_PILOT_PREFLIGHT_REPORT.md`
- `CLEAN_EXPERIMENT_REVALIDATION_PLAN.md`
- `CLEAN_DATA_PROTOCOL_REPORT.md`
- `configs/academic_rare_class_clean.yaml`
- `results/clean_data_validation/rare_class/seed_42/`
- `scripts/run_clean_e1_pilot.py`
- `src/clean_e1_runner.py`
- `tests/test_clean_e1_runner.py`
