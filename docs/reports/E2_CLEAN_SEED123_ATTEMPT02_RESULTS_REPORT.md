# E2 Clean Rare-Class Seed 123 — Attempt02 Sonuç Raporu

**Deney çalıştırması:** `COMPLETED` (run manifesti).  
**Bağımsız kabul/doğrulama kararı:** `PARTIAL` — checkpoint’in seçilen state hash’i ve test state eşitliği doğrulandı; fakat final test state hash’i ayrı bir literal alan olarak kalıcı sonuç kaydına yazılmamış. Görevde istenen bütün checkpoint kayıt şartı bu nedenle tam karşılanmış sayılmıyor.  
**Seed 2026:** Çalıştırılmadı.

Bu rapor, yalnızca `e2_rare_seed123_attempt02` altındaki yeni, tamamlanmış çalışmanın sonuçlarını kullanır. Önceki FAILED Seed 123 attempt’ın kısmi `fed_sample` metrikleri bu rapora alınmamıştır.

## 1. Deney protokolü ve veri doğrulaması

| Ayar | Değer / durum |
|---|---|
| Protokol ve seed | Rare-Class Clean, seed 123 |
| Train / validation / test | 600 / 1.000 / 5.000; her biri 46 özellik |
| İstemci | 3; sınıf-tabakalı IID partition, istemci boyutları 204 / 200 / 196 |
| Federatif ayarlar | SGD, learning rate 0.20, 3 local epoch, regularization 0.20, en fazla 5 round, Crammer–Singer |
| Nyström | Rank 16, kernel subsample 64, synthetic landmarks, seed 123 |
| Aggregation | `fed_sample`, `fed_class_noise` |
| Merkezi kontrol | Rank-16 Nyström precomputed-kernel SVC, C=5, class weight=balanced |
| Gürültü / DP | Kuantum gürültüsü kapalı; privacy mode `locality` |
| Sınıf sırası | Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware |
| Split overlap | Train–validation 0; train–test 0; validation–test 0 |
| Malware desteği | Train 10; validation 20; test 88 |
| Legacy cache | Kullanılmadı |
| Run durumu / toplam süre | Manifest `COMPLETED`; 150.939 saniye |

Clean NPZ SHA-256 değerleri E1 seed 123 referansı ile eşleşti; preprocessing artifact hash’i `fe9b5ee655c075f4c60dc7c6e3bbceabee59f27de1d7364694483cbeaf14b6d6`. Run manifesti train-only fit ve validation/test transform-only provenance’ini, ayrıca üç dönüşümün E1 kodlanmış dizileriyle bit-eşit olduğunu kaydediyor. Model seçimi test verisinden bağımsız olarak validation fixed-9 Macro-F1, eşitlikte validation Balanced Accuracy ve son eşitlikte daha erken round kuralını kullandı.

## 2. Üç yöntemin test sonuçları

| Yöntem | Accuracy | Balanced Accuracy | Fixed-9 Macro-F1 | Weighted-F1 | Validation Macro-F1 | Seçilen round | Kaynak |
|---|---:|---:|---:|---:|---:|---:|---|
| Federatif Nyström — `fed_sample` | 0.157400 | 0.260930 | 0.151888 | 0.081443 | 0.147885 | 5 | `results.json`, `fed_sample/test_metrics.json` |
| Federatif Nyström — `fed_class_noise` | 0.158200 | 0.261956 | 0.152491 | 0.081514 | 0.148694 | 5 | `results.json`, `fed_class_noise/test_metrics.json` |
| Merkezi Nyström SVC | 0.172600 | 0.286628 | 0.166978 | 0.086237¹ | 0.171323 | Uygulanamaz | `results.json` |

¹ Merkezi SVC için weighted-F1 ayrı alan olarak raporlanmamış. Değer, kayıtlı sınıf F1 ve test support’larından hesaplanmıştır; yeni model değerlendirmesi değildir.

Kalite ağırlıklı yöntem `fed_sample`’a göre test Macro-F1’de **+0.000602**, Balanced Accuracy’de **+0.001026**, Accuracy’de **+0.0008** fark göstermiştir. Bu seed’de kazanım küçüktür; tek seed ile tutarlı veya genel üstünlük sonucu çıkarılamaz. Merkezi SVC, iki federatif kola göre daha yüksek genel metrikler verdi; ancak merkezi SVC’nin optimizasyonu ile federatif SGD’nin hedefi/çözüm yolu eşdeğer değildir, bu fark yalnızca federasyona bağlanamaz.

## 3. Sınıf bazlı test Precision / Recall / F1

| Sınıf (support) | fed_sample P / R / F1 | fed_class_noise P / R / F1 | Merkezi SVC P / R / F1 |
|---|---:|---:|---:|
| Benign (100) | 0.3200 / 0.3200 / 0.3200 | 0.3232 / 0.3200 / 0.3216 | 0.2681 / 0.3700 / 0.3109 |
| DDoS (2,825) | 0.6667 / 0.0021 / 0.0042 | 0.6667 / 0.0021 / 0.0042 | 0.1667 / 0.0004 / 0.0007 |
| DoS (501) | 0.1370 / 0.9920 / 0.2407 | 0.1370 / 0.9920 / 0.2407 | 0.1358 / 0.9940 / 0.2390 |
| Mirai (300) | 0 / 0 / 0 | 0 / 0 / 0 | 0.2727 / 0.0100 / 0.0193 |
| Recon (453) | 0.2564 / 0.0221 / 0.0407 | 0.2500 / 0.0221 / 0.0406 | 0.2353 / 0.0088 / 0.0170 |
| Spoofing (200) | 0.3284 / 0.1100 / 0.1648 | 0.3284 / 0.1100 / 0.1648 | 0.3125 / 0.1000 / 0.1515 |
| Web (433) | 0.4019 / 0.3926 / 0.3972 | 0.3919 / 0.4018 / 0.3968 | 0.4098 / 0.5774 / 0.4794 |
| BruteForce (100) | 0.0887 / 0.4300 / 0.1470 | 0.0885 / 0.4300 / 0.1468 | 0.1014 / 0.3600 / 0.1582 |
| Malware (88) | 0.0391 / 0.0795 / 0.0524 | 0.0443 / 0.0795 / 0.0569 | 0.1053 / 0.1591 / 0.1267 |

`DDoS` → `DoS` karışıklığı belirgin biçimde sürüyor: iki federatif modelde 2,825 DDoS örneğinin 2,776’sı DoS olarak sınıflandı ve yalnızca 6’sı doğru DDoS tahmini aldı. Merkezi Nyström SVC’de 2,789 DDoS örneği DoS tahmini aldı ve 1’i doğru sınıflandı. Düşük sınıf destekleri ve tek test split’i dikkate alınmalıdır.

Tam sınıf metrikleri ve üç tam confusion matrix `results/clean_revalidation/e2_rare_seed123_attempt02/results.json` ve her yöntemin `test_metrics.json` dosyalarındadır.

## 4. Validation round gelişimi

| Round | fed_sample Macro-F1 | fed_sample BA | fed_class_noise Macro-F1 | fed_class_noise BA |
|---:|---:|---:|---:|---:|
| 1 | 0.113987 | 0.191111 | 0.113987 | 0.191111 |
| 2 | 0.100444 | 0.196472 | 0.100444 | 0.196472 |
| 3 | 0.132518 | 0.242222 | 0.132518 | 0.242222 |
| 4 | 0.143506 | 0.258889 | 0.148583 | 0.267707 |
| 5 | 0.147885 | 0.266596 | 0.148694 | 0.267707 |

Her iki yöntemde en iyi validation checkpoint round 5 seçildi. Federatif tur metrikleri, seçimin yalnız validation üzerinden yapıldığını gösteriyor.

## 5. Checkpoint ve provenance doğrulaması

| Kontrol | fed_sample | fed_class_noise |
|---|---|---|
| Checkpoint mevcut, pickle okunuyor | PASS | PASS |
| Seçilen round / validation seçimi | 5 / PASS | 5 / PASS |
| Checkpoint SHA-256 ile run manifest kaydı | PASS — `83c441933b29ae9728d072f10a6bbeb01c42a10aab2e766c3d6dc582788124d8` | PASS — `315c7a47d5ca8b24cb57832aa205454a8b4aa95613e89b1c2c02d93af237d208` |
| Checkpoint state hash ile içindeki GlobalState | PASS — `737b6a77b3ac` | PASS — `213bb3755c24` |
| Dataset fingerprint alt manifestle eşleşiyor | PASS — `123a94e7bc3bd13c32acf2a535fd64d2d557714cd4b2d4dbc77b4071dea544e8` | PASS — aynı fingerprint |
| Config fingerprint / seed / aggregation | PASS — config `1779f53586265e68059cfd3a8afa5686121363e38952b14ba790b6de4bb6d0d8`, seed 123 | PASS — aynı config, seed 123; aggregation `fed_class_noise` |
| Partition fingerprint’leri | PASS — üç partition hash’i parent manifestle eşleşiyor | PASS — aynı partition hash’leri |
| Landmark / Nyström dönüşümü | PASS — run manifest ve alt manifestlerle eşleşiyor | PASS — iki aggregation kolunda ortak |
| Seçilmiş state ve test state eşitliği | PASS — kalıcı `selected_state_matches_final_test_state=true` | PASS — kalıcı `selected_state_matches_final_test_state=true` |
| Final test state hash’inin ayrı literal kaydı | **PARTIAL** — sonuçlarda ayrı `test_model_state_hash` alanı yok | **PARTIAL** — sonuçlarda ayrı `test_model_state_hash` alanı yok |

Run manifestindeki `selected_checkpoint_artifacts` kayıtları seçilen state hash’ini ve `matches_test_state=true` bilgisini taşıyor; checkpoint state hash’i de dosyadan doğrulandı. Buna rağmen bağımsız kabul koşulunda istenen final test state hash’i ayrı bir string alanı olarak `results.json`/`run_manifest.json` içinde bulunmuyor. Çalışma anındaki eşitlik iddiası kayıtlıdır fakat iki digest’in açıkça kalıcılaştırılması şartı tam karşılanmamıştır. Bu nedenle deney koşusu manifestte başarılı olsa da bu raporun sıkı doğrulama kararı **PARTIAL**’dır; seed 2026’ya geçilmemiştir.

## 6. Aggregation ve seed 42 ile sınırlı karşılaştırma

| Model | Seed | Macro-F1 | Balanced Accuracy | DDoS Recall | Malware Recall | Seçilen round |
|---|---:|---:|---:|---:|---:|---:|
| fed_sample | 42 | 0.094912 | 0.230625 | 0.005310 | 0.011364 | 5 |
| fed_sample | 123 | 0.151888 | 0.260930 | 0.002124 | 0.079545 | 5 |
| fed_class_noise | 42 | 0.094484 | 0.230368 | 0.005310 | 0.011364 | 5 |
| fed_class_noise | 123 | 0.152491 | 0.261956 | 0.002124 | 0.079545 | 5 |
| Central Nyström SVC | 42 | 0.146199 | 0.267171 | 0.004602 | 0.090909 | Uygulanamaz |
| Central Nyström SVC | 123 | 0.166978 | 0.286628 | 0.000354 | 0.159091 | Uygulanamaz |

Seed 123’te `fed_class_noise`, `fed_sample`’dan yalnızca az farkla yüksek sonuç verdi; seed 42’de ise `fed_sample` çok az daha yüksekti. Bu iki seed’de kalite ağırlıklandırmanın tutarlı bir üstünlüğü gösterilmedi. Her iki seed’de merkezi Nyström SVC’nin Macro-F1 ve BA değerleri daha yüksek olsa da bu sonuç iki örneklem/seed için betimseldir ve merkezi SVC ile federatif SGD’nin optimizasyon farklarını içerir. Seed’ler aynı kaynak havuzundan oluşturulmuştur; bağımsız veri kümesi tekrarı değildir. Seed 2026 çalıştırılmadığından üç seed ortalaması veya standart sapması hesaplanmamıştır.

## 7. Runtime ve iletişim

| Yöntem | Yöntem runtime (s) | Kernel süreleri / diğer süre | İletişim (byte) |
|---|---:|---|---:|
| fed_sample | 44.716 | Federatif ölçüm; test kernel dahil | 101,646 |
| fed_class_noise | 51.269 | Federatif ölçüm; test kernel dahil | 101,646 |
| Central Nyström SVC | Fit 0.009 | Kernel train 2.862; validation 4.291; test 39.897 s | Uygulanamaz |
| Tüm runner | 150.939 | Run manifest toplamı | İki federatif kol ayrı ayrı 101,646 byte |

İletişim sayıları Python payload/mesaj muhasebesidir; fiziksel ağ trafiği, gecikme veya secure aggregation ölçümü değildir. Merkezi yöntem için iletişim maliyeti uygulanamaz.

## 8. Bilimsel sınırlamalar ve sonuç

Bu, seed 123’e ait tek rare-class clean koşusudur. DDoS test desteği 2,825 olsa da DDoS Recall her üç yöntemde de çok düşüktür; DoS Recall yaklaşık 0.99 iken DDoS örneklerinin büyük bölümü DoS’a kaymıştır. Malware desteği 88’dir ve recall federatif modellerde 0.0795, merkezi modelde 0.1591’dir; bu sınıf düzeyindeki sonuçlar genelleme kanıtı değildir.

`fed_class_noise` ile `fed_sample` farkı bu koşuda küçüktür. Merkezi SVC ile federatif SGD farklı optimizasyon prosedürleri kullandığından aralarındaki farkı saf federasyon etkisi olarak yorumlamak doğru olmaz. Sistem tek süreçli yazılım simülasyonudur; `locality` DP veya secure aggregation garantisi vermez. Seed 2026 çalıştırılmadığından çok-seed değerlendirme tamamlanmamıştır.

**Nihai durum:** Üç model de çalışmış, test sonuçları ve validation checkpoint’leri üretilmiştir; run manifesti `COMPLETED` olarak kaydedilmiştir. Ancak kullanıcının istediği ayrı final-test-state hash alanı kalıcı sonuçlarda eksik olduğundan, bu görev için bağımsız kabul kararı **PARTIAL** olarak bırakılmıştır. Seed 2026 ve başka deney başlatılmamıştır.

### Kaynak artifact’ler

- `results/clean_revalidation/e2_rare_seed123_attempt02/run_manifest.json`
- `results/clean_revalidation/e2_rare_seed123_attempt02/results.json`
- `results/clean_revalidation/e2_rare_seed123_attempt02/fed_sample/{experiment_manifest.json,round_metrics.csv,test_metrics.json,selected_validation_checkpoint.pkl}`
- `results/clean_revalidation/e2_rare_seed123_attempt02/fed_class_noise/{experiment_manifest.json,round_metrics.csv,test_metrics.json,selected_validation_checkpoint.pkl}`
- `results/clean_revalidation/e2_rare_seed42_attempt02/{run_manifest.json,results.json}` (salt okunur seed-42 karşılaştırması)
