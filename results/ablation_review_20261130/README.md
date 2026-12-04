# Hakem revizyonu ablasyon deneyleri (2026-11-30)

Amaç: Hakem notlarındaki M1 (düşük başarımın kaynağı) ve M2 (merkezi–federatif karıştırıcı etken) maddelerini yanıtlamak.

- `qk.py`: Projenin `src/quantum_kernel.py` (RY + halka IsingZZ, 2 tekrar, sadakat çekirdeği), `GlobalPreprocessor` (sabit sütun atma, RobustScaler, PCA random_state=42, [0, π] MinMax + kırpma) ve `federation.py` Nyström kuralının (göreli 1e-8 / mutlak 1e-10 eşik, ρ=1e-6) NumPy ile durum vektörü düzeyinde yeniden uygulanması.
- `validate.py`: Doğrulama. Kayıtlı E1 QKSVM (0.1255 / 0.2404 / 0.2312) ve E2 merkezi Nyström-SVC (0.146199 / 0.166978 / 0.228466) test Macro-F1 değerlerini birebir yeniden üretir; ön işleme farkı < 2e-13.
- `run_abl.py`, `run_abl2.py`: Tam çekirdekli QKSVM ve RBF-SVM; PCA k ∈ {4, 6, 8}, açı ölçeği c ∈ {0.1, 0.25, 0.5, 1, 1.5, 2} → `ablation_A*.csv`.
- `run_abl3.py`: Nyström dayanak sayısı m ∈ {16 … 256}, sentetik ve eğitim verisi dayanakları; Φ üzerinde RBF → `ablation_B.csv`.
- `run_abl4.py`: Federatif yerel kuralla aynı merkezi Crammer–Singer kareli-hinge tam yığın GD referansı → `ablation_D.csv`.

Veri: `results/clean_revalidation/e1_rare_seed{42,123,2026}/data/clean_encoded_splits.npz`. Seçim: C ∈ {0.1, 1, 5, 10, 50} × sınıf ağırlığı {dengeli, yok}, doğrulama Sabit-9 Macro-F1 → dengeli doğruluk → küçük C; test yalnız nihai değerlendirmede.

## Federatif optimizasyon bütçesi (2026-12-04)

- `fed_budget.py` (E2, IID) ve `fed_budget_e3.py` (E3, Dirichlet): Projenin kendi `src.data_pipeline` ve `src.federation.run_federated_experiment` fonksiyonlarını, kayıtlı E2/E3 yapılandırmaları, istemci bölüntüleri ve dayanak noktalarıyla çağırır; yalnızca bütçe (tur, yerel adım, η, λ, çalışma kümesi) değiştirilir. Varsayılan (kayıtlı) bütçeyle çalıştırıldığında kayıtlı E2 (0.0949 / 0.1519 / 0.1511) ve 24 E3 test Macro-F1 değerini birebir yeniden üretir.
- Izgara: tur × yerel adım ∈ {20×15, 100×3} (E3'te yalnız 20×15), η ∈ {0.05, 0.2, 1}, λ ∈ {0, 0.02, 0.2}; E2'de çalışma kümesi ∈ {64 satır, tüm yerel veri}. Seçim her tohum/kol için yalnız doğrulama Macro-F1 ile; test tek kez.
- `summarise_fed_budget.py` → `ablation_E_e2_grid.csv`, `ablation_E_e2_selected.csv`, `ablation_E_e3_grid.csv`, `ablation_E_e3_selected.csv`, `ablation_E_e3_recorded_budget.csv`.
- Özet: E2 ayarlı federatif fed_sample 0.2500 ± 0.0075 (64 satır), fed_class_noise 0.2506 ± 0.0094; merkezi Nyström-SVC 0.1805, ayarlı merkezi GD 0.2437. E3'te ayarlı bütçe 24/24 hücrede test Macro-F1'i artırır (ortalama +0.0801).

Örnek: `python results/ablation_review_20261130/fed_budget.py --seed 42 --agg fed_sample --rounds 20 --local-steps 15 --lr 1.0 --reg 0.0 --subsample 64 --out out.json`
