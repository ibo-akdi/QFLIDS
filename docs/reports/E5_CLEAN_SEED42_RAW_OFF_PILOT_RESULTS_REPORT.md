# E5 Clean Seed 42 Raw-Off Pilot Results

**Date:** 2026-10-29  
**Experiment:** E5 Clean Rare-Class, Seed 42, `raw_off`  
**Output:** `results/clean_revalidation/e5_rare_seed42_alpha1/raw_off/`

## 1. Durum özeti

| Değerlendirme ekseni | Sonuç |
|---|---|
| Execution status | **COMPLETED** |
| Artifact/provenance | **PASS** |
| Scientific interpretation | Ham, unclipped ve gürültüsüz utility referansı; DP koşusu değildir |
| Model eğitimi | Tek E5 koşusu; 3 istemci, en fazla 5 round |
| Sonraki `clip_only` koşusu | **NOT READY** — kullanıcı onayıyla ayrı aşamada yürütülmeli |

Seed 42 raw-off komutu bir kez çalıştırıldı. Test verisi validation checkpoint seçimi tamamlanıp checkpoint diske yazıldıktan sonra değerlendirildi. Kod, config, E1/E2/E3 sonuçları, clean data artifact’leri ve makale değiştirilmedi.

## 2. Dry-run ve frozen config doğrulaması

Execute öncesi CLI dry-run başarılı oldu. Çıktı yolu boştu ve dry-run output oluşturmadı.

| Kontrol | Doğrulanan değer | Sonuç |
|---|---|---|
| Config | `configs/e5_clean_rare_alpha1_reference.yaml` | PASS |
| Config SHA-256 | `e222620276406a5dd8984b45c8e382d7828b19deb33a2d5cb7a32e71ee175e7f` | PASS |
| Seed / condition | 42 / `raw_off` | PASS |
| Veri protokolü | Rare-Class Clean; 600 / 1,000 / 5,000 | PASS |
| Girdi özellikleri | 46 ham özellik, 4 train-fitted PCA özelliği, 9 sınıf | PASS |
| E1 preprocessing SHA-256 | `eeb9e61955c470e70157e6cb5c5920f3bbefe00c56da22c2f344e2fc2f4d1644` | PASS |
| Clean split overlap | train-validation 0; train-test 0; validation-test 0 | PASS |
| Eski cache | Kullanılmadı | PASS |

Sınıf sırası: Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware.

## 3. Veri, partition ve model provenance

Train/validation/test NPZ SHA-256 değerleri sırasıyla:

- Train: `3b6adc3338258001fb06beb9bfbae319d4cc04097de3b711a0b4977dcfe6bacb`
- Validation: `d1518519627f0ed22aad28ce6b5204510ef0184b718bf89e212fc4ea49d18f44`
- Test: `3c3b39575b187d05f4c3249c6898d3c0565f3062651091f50fda45739545db92`

Gerçek sınıf-tabakalı Dirichlet partition, α=1.0 için Seed 42 E3 clean referansıyla eşleşti:

| İstemci | Train örnek sayısı |
|---:|---:|
| 0 | 103 |
| 1 | 215 |
| 2 | 282 |

Partition SHA-256 `b397a5a0c2159a176cddcb326ba0f2d718702d4cdcc75087c905aa5cea2fc7e3` olarak doğrulandı.

E5, E3 alpha=1 Seed 42 provenance’ıyla aşağıdaki değerlerde eşleşti:

| Bileşen | SHA-256 / state hash | Sonuç |
|---|---|---|
| Synthetic landmark | `1d85d5f96f74829a187826efacf11e5d250c7cab3cee78b3ad70e4e2db1e017a` | E3 ile eşleşti |
| Nyström dönüşümü | `95224be3d07dff32a14fbee2286f08f976645112043bc01657b8c1f0ebcb9dd3` | E3 ile eşleşti |
| Başlangıç model state’i | `3fdab9c0e489` (12 karakterlik state hash) | E3 ile eşleşti |
| Effective Nyström rank | 16; beş round’un tamamında 16 | PASS |
| İstemci katılımı | Her round 3/3 | PASS |

Model dört kübitli sabit fidelity kernel, 16 synthetic landmark ve rank-16 Nyström yapılandırmasını kullandı. Kernel ve Nyström hesaplamaları gerçek çalıştırmada yapıldı; ancak bu koşu fiziksel kuantum donanımında çalıştırılmadı.

## 4. Aggregation ve raw-off privacy dispatch

Gerçek sunucu aggregation stratejisi `uniform` olarak kuruldu. Beş round’un her birinde kaydedilen ağırlıklar `[1/3, 1/3, 1/3]` ve toplamı 1’di. `fed_sample` veya `fed_class_noise` kullanılmadı; istemci büyüklüklerinin farklı olması uniform ağırlıkları değiştirmedi.

`raw_off` dispatch’i `privacy_mode="locality"` idi. Sonuç artifact’inde clipping ve Gaussian noise kapalı; epsilon, delta, sigma ve privacy accounting alanları null. Mevcut istemci kod yolunda `locality`, `clip` ve `dp` dallarının dışında kaldığı için update clipping, Gaussian sampler ve secure RNG çağrısı yapılmadı.

Bu deney DP değildir. Differential Privacy, secure aggregation veya uçtan uca gizlilik garantisi göstermez. Federatif eğitim tek süreçli yazılım simülasyonudur.

## 5. Validation checkpoint ve state provenance

Checkpoint seçimi sabit dokuz sınıflı validation Macro-F1, eşitlikte validation Balanced Accuracy ve yine eşitlikte daha erken round kuralına göre yapıldı. Kaydedilen validation değerleri:

| Round | Fixed-9 validation Macro-F1 | Validation Balanced Accuracy | Ağırlıklar | Rank |
|---:|---:|---:|---|---:|
| 1 | 0.097131 | 0.215784 | 1/3, 1/3, 1/3 | 16 |
| 2 | 0.117664 | 0.227679 | 1/3, 1/3, 1/3 | 16 |
| 3 | 0.120753 | 0.231216 | 1/3, 1/3, 1/3 | 16 |
| 4 | 0.123718 | 0.229824 | 1/3, 1/3, 1/3 | 16 |
| 5 | **0.132952** | **0.234362** | 1/3, 1/3, 1/3 | 16 |

Seçilen round 5’tir ve validation sıralama kuralıyla yeniden doğrulandı. Checkpoint `selected_validation_checkpoint_round_05.pkl` adıyla kaydedildi.

- Checkpoint dosyasının tam SHA-256 değeri: `fd470b9f81c26b523cad62636f75bee3a003bb5b49d0426392f954dc9224c07d`
- Seçilen model-state hash’i: `cb941ac00333` (12 karakterlik SHA-256 tabanlı state hash)
- Final test model-state hash’i: `cb941ac00333`
- Checkpoint’ten yeniden yüklenen state’in seçilmiş round ve provenance bilgileri doğrulandı.
- Test değerlendirmesi checkpoint seçimi tamamlandıktan sonra yapıldı; test checkpoint seçimine katılmadı.

Checkpoint model parametreleri içerir ve DP kapsamında korunmuş kabul edilmemelidir; herkese açık yayımlanmamalıdır.

## 6. Test sonuçları

Confusion matrix’ten metrikler yeniden hesaplandı. Yeniden hesaplama ve `results.json` değerleri kayan nokta toleransı içinde eşleşti.

| Metrik | Test sonucu |
|---|---:|
| Accuracy | 0.156000 |
| Balanced Accuracy | 0.232352 |
| Fixed-9 Macro-F1 | 0.126699 |
| Weighted-F1 | 0.091263 |

### Sınıf bazlı performans

| Sınıf | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Benign | 100 | 0.181818 | 0.020000 | 0.036036 |
| DDoS | 2,825 | 0.400000 | 0.012743 | 0.024700 |
| DoS | 501 | 0.134106 | 0.900200 | 0.233437 |
| Mirai | 300 | 0.179661 | 0.176667 | 0.178151 |
| Recon | 453 | 0.299632 | 0.359823 | 0.326981 |
| Spoofing | 200 | 0.431373 | 0.110000 | 0.175299 |
| Web | 433 | 0.294118 | 0.023095 | 0.042827 |
| BruteForce | 100 | NR* | 0.000000 | 0.000000 |
| Malware | 88 | 0.070261 | 0.488636 | 0.122857 |

`NR*`: model BruteForce olarak hiçbir test örneği tahmin etmediği için precision tanımsızdır. Fixed-9 Macro-F1 hesabında bu sınıfın F1 katkısı sıfırdır.

### Confusion matrix

Satırlar gerçek, sütunlar tahmin edilen sınıftır. Sınıf sırası üstte belirtilmiştir.

| Gerçek \ Tahmin | Benign | DDoS | DoS | Mirai | Recon | Spoofing | Web | BruteForce | Malware |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benign | 2 | 9 | 0 | 3 | 44 | 12 | 2 | 0 | 28 |
| DDoS | 0 | 36 | 2,651 | 125 | 1 | 0 | 0 | 0 | 12 |
| DoS | 0 | 6 | 451 | 44 | 0 | 0 | 0 | 0 | 0 |
| Mirai | 0 | 2 | 240 | 53 | 0 | 0 | 0 | 0 | 5 |
| Recon | 3 | 19 | 21 | 60 | 163 | 5 | 11 | 0 | 171 |
| Spoofing | 3 | 15 | 0 | 6 | 68 | 22 | 2 | 0 | 84 |
| Web | 3 | 3 | 0 | 2 | 181 | 12 | 10 | 0 | 222 |
| BruteForce | 0 | 0 | 0 | 2 | 44 | 0 | 7 | 0 | 47 |
| Malware | 0 | 0 | 0 | 0 | 43 | 0 | 2 | 0 | 43 |

Bu tek koşuda model DDoS örneklerinin çoğunu DoS olarak sınıflandırdı; BruteForce için hiç tahmin üretmedi. Bunlar performans sınırlılıklarıdır, ancak runner’ın teknik execution/provenance kontrollerinden ayrı değerlendirilmelidir. Sonuç yalnızca bu temiz rare-class örneklemine ve tek seed’e aittir.

## 7. Runtime ve iletişim muhasebesi

| Ölçüm | Değer |
|---|---:|
| Beş eğitim round’unun toplamı | 8.757 s |
| End-to-end runtime | 37.680 s |
| Serialized upload | 38,621 byte |
| Serialized download | 61,815 byte |
| Toplam serialized mesaj muhasebesi | 100,436 byte |

İletişim sayıları süreç içindeki serialize edilmiş mesaj boyutlarının muhasebesidir; fiziksel ağ üzerinden ölçülmemiştir. Kernel’e özgü ayrı bir süre raporlanmadı.

## 8. Artifact bütünlüğü ve hassas veri taraması

Çıktı dizininde dört dosya bulundu: `config_snapshot.yaml`, `results.json`, `run_manifest.json` ve seçilmiş checkpoint. `run_manifest.json` durumu `COMPLETED`; sonuç ve manifest dosya hash’leri kayıtlarla eşleşti.

Genel JSON, manifest, config snapshot ve checkpoint metadata/model-state alan adları hassas anahtar listesine karşı tarandı: **yasak alan eşleşmesi bulunmadı**. İstemci update tensoru/normu, gürültü vektörü veya RNG seed/state’i bu artifact’lerde bulunmadı. Checkpoint model parametreleri içerdiğinden hassas bir artifact olarak ele alınmalı; tarama bu parametrelerin veya validation/test-derived bilgilerin DP koruması altında olduğu anlamına gelmez.

## 9. Artifact envanteri

| Dosya | Boyut (byte) | SHA-256 |
|---|---:|---|
| `config_snapshot.yaml` | 2,082 | `751518c09535bcfde845b13f4861a212ca4de5130bfb7693459b44d8833a70f1` |
| `results.json` | 7,866 | `13f55434bd6480841265de1f6346e52cb625a7a56e9c5e4679e95986850a7b59` |
| `run_manifest.json` | 2,349 | `645dd6f5356a1a79caaa1cd0e3244cc9523305b173fc075e503c95d9b828f5fd` |
| `selected_validation_checkpoint_round_05.pkl` | 7,379 | `fd470b9f81c26b523cad62636f75bee3a003bb5b49d0426392f954dc9224c07d` |

## 10. Bilimsel yorum ve sonraki koşul

Bu sonuç, E5 raw-off ham utility referansıdır. Macro-F1 düşük (0.126699) ve özellikle DDoS, Benign, Web ve BruteForce recall değerleri düşüktür; DoS recall değeri yüksek olmakla birlikte çok sayıda DDoS örneğinin DoS’a kayması genel sınıflandırmayı sınırlar. Bu bulgu yöntem üstünlüğü, quantum advantage veya gizlilik faydası göstermez.

**Sonraki clipping-only pilotu: READY FOR SEPARATE PREFLIGHT, NOT EXECUTED.** Raw-off koşusu E5 orchestration, uniform aggregation, kernel/Nyström provenance, checkpoint ve artifact filtrelemesini gerçek eğitimde doğrulamıştır. Clipping-only ve secure Gaussian koşullarının gerçek eğitim davranışı bu çalışmayla doğrulanmamıştır; bunlar ayrı execute izni ve ayrı koşu gerektirir.

`raw_off` için Differential Privacy yoktur. Bu tek süreçli simülasyon gerçek dağıtık istemci izolasyonu, secure aggregation veya fiziksel ağ performansı göstermez. Üç-seed genellemesi veya istatistiksel anlamlılık çıkarımı yapılmamıştır.
