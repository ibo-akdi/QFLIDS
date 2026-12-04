# Hakem revizyonu ablasyon deneyleri (2026-11-30)

Amaç: Hakem notlarındaki M1 (düşük başarımın kaynağı) ve M2 (merkezi–federatif karıştırıcı etken) maddelerini yanıtlamak.

- `qk.py`: Projenin `src/quantum_kernel.py` (RY + halka IsingZZ, 2 tekrar, sadakat çekirdeği), `GlobalPreprocessor` (sabit sütun atma, RobustScaler, PCA random_state=42, [0, π] MinMax + kırpma) ve `federation.py` Nyström kuralının (göreli 1e-8 / mutlak 1e-10 eşik, ρ=1e-6) NumPy ile durum vektörü düzeyinde yeniden uygulanması.
- `validate.py`: Doğrulama. Kayıtlı E1 QKSVM (0.1255 / 0.2404 / 0.2312) ve E2 merkezi Nyström-SVC (0.146199 / 0.166978 / 0.228466) test Macro-F1 değerlerini birebir yeniden üretir; ön işleme farkı < 2e-13.
- `run_abl.py`, `run_abl2.py`: Tam çekirdekli QKSVM ve RBF-SVM; PCA k ∈ {4, 6, 8}, açı ölçeği c ∈ {0.1, 0.25, 0.5, 1, 1.5, 2} → `ablation_A*.csv`.
- `run_abl3.py`: Nyström dayanak sayısı m ∈ {16 … 256}, sentetik ve eğitim verisi dayanakları; Φ üzerinde RBF → `ablation_B.csv`.
- `run_abl4.py`: Federatif yerel kuralla aynı merkezi Crammer–Singer kareli-hinge tam yığın GD referansı → `ablation_D.csv`.

Veri: `results/clean_revalidation/e1_rare_seed{42,123,2026}/data/clean_encoded_splits.npz`. Seçim: C ∈ {0.1, 1, 5, 10, 50} × sınıf ağırlığı {dengeli, yok}, doğrulama Sabit-9 Macro-F1 → dengeli doğruluk → küçük C; test yalnız nihai değerlendirmede.
