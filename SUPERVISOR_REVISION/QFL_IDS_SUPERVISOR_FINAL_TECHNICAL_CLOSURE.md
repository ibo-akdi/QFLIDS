# QFL_IDS Supervisor Final Technical Closure

## Nihai karar

# READY FOR SUPERVISOR RECHECK

İki açık teknik konu tamamlandı ve doğrulandı: E5'in gerçek secure Gaussian client-update akışına ait sınırlı telemetri erişim kontrollü, şifreli denetim alanında saklandı; E2'nin seçilmiş federatif karşılaştırması 31415 ve 27182 seed'leriyle genişletilip beş seed üzerinden özetlendi. Odaklı testler ve tam regresyon geçti. Bu karar teknik kanıt paketinin danışman tekrar incelemesine hazır olduğunu belirtir; makalenin venue-format readiness'ini veya formal DP garantisini onaylamaz.

## Danışmanın 10 maddesi

| # | Kontrol | Güncel durum | Kanıt ve yorum |
|---:|---|---|---|
| 1 | Epsilon–Gaussian noise kalibrasyonu | **PASS (uygulama/accounting kapsamı içinde)** | `SUPERVISOR_REVISION/E5_EPSILON_NOISE_AUDIT.md`; gerçek E5 audit manifesti `results/supervisor_revision/e5_mechanism_audit/seed42_eps_0.5_attempt01/run_manifest.json`. ε=.5 için analytic σ=69.3889211455; C=1, sensitivity≤2, beş-round basic composition, OS-backed secure RNG, no amplification. End-to-end DP garantisi değildir. |
| 2 | Gerçek clipping etkinliği/noise telemetrisi | **PASS — restricted audit evidence** | Isolated E5 audit run `results/supervisor_revision/e5_mechanism_audit/seed42_eps_0.5_attempt01/`; telemetry ciphertext `results/supervisor_revision/e5_private_mechanism_audit/seed42_eps_0.5_attempt01/telemetry.dpapi`. Gerçek 15 client-round update için clipping/noise istatistikleri ölçüldü ve işlem sırası doğrulandı. Hassas sayılar yalnız DPAPI ile şifreli dosyada tutulur; bu raporda açığa çıkarılmıyor. |
| 3 | Train/validation/test ayrıklığı | **PASS, event-level limitation** | `SUPERVISOR_REVISION/DATA_SPLIT_AND_LEAKAGE_AUDIT.md`; temiz artifact doğrulamaları: `results/supervisor_revision/clean_artifact_validation.json`. Örneklenmiş clean splitlerde feature-identity overlap sıfırdır. Kaynak CSV'lerde duplicate feature groups vardır; kalıcı event/flow ID bulunmadığından event-level bağımsızlık doğrulanamıyor. |
| 4 | 34→9 etiket eşlemesi | **PASS** | `SUPERVISOR_REVISION/ORIGINAL_34_TO_9_LABEL_MAPPING.md`, `SUPERVISOR_REVISION/original_34_to_9_mapping.csv`; repository taxonomy ve gerçek destek sayımları kullanıldı. Rare-Class quota doğal saldırı prevalansı değildir. |
| 5 | Eğitim örnek sayısı çalışması | **PASS, sınırlandırılmış protokol** | `SUPERVISOR_REVISION/SAMPLE_SIZE_600_1200_2400_4800_REPORT.md`; `results/supervisor_revision/sample_size_study/`. 600/1200/2400/4800 nested çalışma tamamlandı; yüksek n'deki bazı model yolları farklı Nyström protokolü kullandığından sonuçlar tek saf öğrenme eğrisi değildir. |
| 6 | Adil klasik–kuantum karşılaştırması | **PASS, tanımlı feature budget kapsamında** | `SUPERVISOR_REVISION/FAIR_CLASSICAL_VS_QUANTUM_COMPARISON.md`; `SUPERVISOR_REVISION/FIVE_SEED_ROBUSTNESS_REPORT.md`. PCA4 RBF-SVM karşılaştırması matched; raw46 LightGBM ayrı feature-budget kontrolüdür. Quantum superiority gösterilmedi. |
| 7 | Beş seed merkezi karşılaştırması | **PASS, betimleyici** | `SUPERVISOR_REVISION/FIVE_SEED_ROBUSTNESS_REPORT.md`; yeni seed clean data manifestleri ve beş-seed sonuçları. Beş seed aynı kaynak havuzundan örneklenmiştir; bağımsız veri kümeleri değildir. |
| 8 | Beş seed federatif E2 karşılaştırması | **PASS, seçilmiş E2 kapsamı** | `SUPERVISOR_REVISION/E2_FIVE_SEED_FEDERATED_COMPARISON.md`; summary `results/supervisor_revision/e2_five_seed_federated/five_seed_comparison_summary.json`. Seed 42/123/2026/31415/27182, `fed_sample` ve `fed_class_noise`; confusion-matrix metric recomputation PASS, paired Macro-F1 mean -0.006744 ± 0.013690 sample SD. Fark seed'ler arasında tutarlı değil. |
| 9 | E2 Seed 42 checkpoint reproducibility | **PASS for isolated revalidation; archived run remains PARTIAL** | `SUPERVISOR_REVISION/E2_CHECKPOINT_REPRODUCIBILITY_FIX.md`; `results/supervisor_revision/e2_seed42_revalidation/`. Ayrı revalidation her iki arm için round state/checkpoint zincirini ve selected/test state eşleşmesini doğruladı. Eski Attempt02 klasöründeki eksik round-5 artifact oluşturulmadı veya değiştirilmedi; eski sonuç metriklerinin aritmetiği geçerlidir. |
| 10 | Bilimsel anlatı kanıtı | **PASS for technical evidence; manuscript/venue not reapproved** | V3 ve danışman Türkçe makalesi değiştirilmedi. E1–E6 ve yeni E2/E5 kanıtları tanımlı sınırlamalarla sunulabilir. `QFL_IDS` için quantum advantage, federated superiority, physical hardware robustness veya end-to-end DP iddiası desteklenmiyor. Venue formatı ayrıca pending. |

## E5 telemetri ve gizlilik sınırı

Yeni opt-in audit telemetry, varsayılan E5 davranışını değiştirmez. Yalnız allowlist edilmiş Seed 42 `eps_0.5` supervisor output'una uygulanmıştır. Şifreli dosya DPAPI CurrentUser ve korumalı ACL ile tutuldu; plaintext disk üzerinde saklanmadı. Genel manifest/config/results artifact'leri client norm listesi, raw update/noise vektörü ya da secure RNG state içermez. Restricted telemetry hash'i `d5c1887ab4b31787218a052a21265a98b9accdb7f1a397e07fbe7954a32166f8`. Sensitif değerlerin kendileri paylaşılmıyor. Epsilon muhasebesi sabit client update transcript/replacement adjacency varsayımına bağlı sınırlı mekanizma muhasebesidir.

## E2 beş-seed sonuç özeti

| Yöntem | Fixed-9 Macro-F1 mean ± sample SD | Balanced Accuracy mean ± sample SD | Accuracy mean ± sample SD |
|---|---:|---:|---:|
| `fed_sample` | 0.138316 ± 0.024428 | 0.262220 ± 0.024831 | 0.14404 ± 0.01529 |
| `fed_class_noise` | 0.131571 ± 0.026169 | 0.258600 ± 0.027849 | 0.14080 ± 0.01363 |

Sample SD `ddof=1`. Eşleştirilmiş Macro-F1 farkı (`fed_class_noise − fed_sample`) -0.006744 ± 0.013690; yön her seed'de aynı değildir.

Seed 31415 ilk attempt'inin FAILED arşivi saklandı ve özete alınmadı. Strict JSON serialization'daki kullanılmayan locality `dp_epsilon=Infinity` alanı nedeni belirlendi; isolated attempt02'de yalnız bu metadata `null` olarak normalize edildi ve başka non-finite değerlerde fail-closed davranış korundu. Seed 27182 sonuçları yeni output'tan bağımsız kontrol edildi.

## Kod ve doğrulama kayıtları

Bu işte değişen/yeni teknik dosyalar:

- `src/federation.py` — default-off in-memory audit telemetry.
- `src/clean_e5_runner.py` — allowlisted audit dispatch ve restricted persistence.
- `SUPERVISOR_REVISION/private_audit_store.py` — DPAPI/ACL-backed private store.
- `SUPERVISOR_REVISION/run_e2_five_seed_federated.py` — izole iki seed E2 federated driver.
- `tests/test_supervisor_revision_closure.py` — telemetri, private store, seed preflight/output isolation ve metric normalization testleri.

Bu closure aşamasında odaklı test sonucu: **9 passed** (Windows DPAPI/ACL test dahil; 14 import-time matplotlib/pyparsing deprecation uyarısı). Tam regresyon: **396 passed, 2 warning, 0 failed** (55.88 saniye). İki warning sklearn `y_pred contains classes not in y_true` uyarısıdır; mevcut testler prediction-only sınıf durumunu özellikle denetler.

Ana makaleler ve eski E1–E6 arşivleri değiştirilmedi. Yeni E2 sonuçları ve E5 audit sonucu yalnız `results/supervisor_revision/` altında saklandı; üç yeni rapor yalnız `SUPERVISOR_REVISION/` altındadır.

## Kalan sınırlamalar

- Beş seed aynı CICIoT2023 kaynak havuzundandır; bağımsız veri setleri olarak yorumlanamaz.
- Event-level bağımsızlık kalıcı event ID eksikliği nedeniyle gösterilemez.
- E5 telemetry saklama güvenliğine ilişkin güven, Windows kullanıcı profili/DPAPI ve ACL doğrulamasına bağlıdır; ciphertext genel paylaşım için açıklanmadı.
- Bu çalışma formal end-to-end DP, secure aggregation veya DP-SGD kanıtı sağlamaz.
- Aggregation farkları betimleyicidir; beş seed üzerinden genel üstünlük/anlamlılık iddiası yoktur.
- E2 historical Seed 42 round-5 selected checkpoint eksikliği, yalnız ayrı revalidation ile karşılanmıştır; tarihî klasör değiştirilmemiştir.
- Venue-specific formatting ve final manuscript approval bu görev kapsamında yapılmadı.
