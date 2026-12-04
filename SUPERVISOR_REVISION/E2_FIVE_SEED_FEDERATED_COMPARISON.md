# E2 Five-Seed Federated Comparison

## Durum ve kapsam

**COMPLETED — five-seed, two-arm selected E2 federated comparison.** Seed'ler 42, 123, 2026, 31415 ve 27182'dir. Her seed için yalnız `fed_sample` ve `fed_class_noise` çalıştırılmıştır; bu genişletme kapsamında merkezi karşılaştırma yeniden eğitilmemiştir.

Yeni sonuçlar yalnızca `results/supervisor_revision/e2_five_seed_federated/` altında bulunur. Özet artifact: `five_seed_comparison_summary.json` (SHA-256 `1a0751b63ce7b39ef4e8c48ddd47fe8ade1812139250c8a31258acda4d074586`). Her iki yeni seed'in manifestleri `COMPLETED`; bağımsız metrik ve checkpoint doğrulaması geçti.

## Eşdeğerlik denetimi

Yeni seed'ler mevcut E2 clean protokol şablonuna karşı doğrulandı: Rare-Class Clean; 600/1000/5000 train-validation-test; 46 ham özellik; dokuz sabit sınıf sırası; train-only RobustScaler → PCA(4, random_state=42) → [0, π] dönüşümü; 3 IID-stratified istemci; 5 round; tüm istemciler; SGD, 3 local epoch, learning rate 0.20, regularization 0.20; C=5 balanced Crammer–Singer; rank-16 synthetic Nyström landmark ve kernel subsample 64; iki aynı aggregation kolu; validation fixed-9 Macro-F1, sonra balanced accuracy, sonra erken round checkpoint seçimi; test yalnız seçimden sonra. Yeni örneklemlerde split overlap sıfır ve her kol aynı seed içindeki ortak başlangıç/partition/kernel provenance'ını kullandı.

Yeni örnekleme artifact'leri `results/supervisor_revision/sample_size_study/data_attempt02/` içindedir. Seed 31415 NPZ SHA-256 `41e14ca107bbda904ff0370f3bb9b861c489b637d7b02ad4771cbc6438ed99d9`, seed manifest SHA-256 `15c7351ebabee997a2bc45db401a86c7922914d80430b4986e2850109abcb331`. Seed 27182 NPZ SHA-256 `6eeb5f5a85b2c8efcc19418c2faadb15a68f0d0176e3c3453aa8f2204487189e`, seed manifest SHA-256 `4ae8a1c7673d8514de19a8f0be53742125c6fe78fb82ea56ec29ad3139c0ddb7`.

## Per-seed test sonuçları

Metrikler sabit dokuz sınıflı confusion matrix'lerden yeniden hesaplandı. Her yeni seed'de checkpoint tam dosya SHA-256'sı, seçilen round ve selected/final-test state eşitliği doğrulandı.

| Seed | fed_sample Macro-F1 | fed_sample BA | fed_sample acc. | Seçilen round | fed_class_noise Macro-F1 | fed_class_noise BA | fed_class_noise acc. | Seçilen round | Paired Δ Macro-F1 (noise − sample) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.094912 | 0.230625 | 0.1334 | 5 | 0.094484 | 0.230368 | 0.1332 | 5 | -0.000427 |
| 123 | 0.151888 | 0.260930 | 0.1574 | 5 | 0.152491 | 0.261956 | 0.1582 | 5 | +0.000602 |
| 2026 | 0.151118 | 0.278583 | 0.1432 | 5 | 0.151145 | 0.278583 | 0.1432 | 5 | +0.000027 |
| 31415 | 0.144602 | 0.247436 | 0.1610 | 1 | 0.113478 | 0.230366 | 0.1470 | 2 | -0.031124 |
| 27182 | 0.149058 | 0.293526 | 0.1252 | 3 | 0.146258 | 0.291727 | 0.1224 | 3 | -0.002800 |

## Beş seed özeti

Sample SD `ddof=1` ile hesaplandı.

| Aggregation | Fixed-9 Macro-F1 mean ± sample SD | Balanced Accuracy mean ± sample SD | Accuracy mean ± sample SD |
|---|---:|---:|---:|
| fed_sample | 0.138316 ± 0.024428 | 0.262220 ± 0.024831 | 0.14404 ± 0.01529 |
| fed_class_noise | 0.131571 ± 0.026169 | 0.258600 ± 0.027849 | 0.14080 ± 0.01363 |

Eşleştirilmiş `fed_class_noise − fed_sample` Macro-F1 farkı seed başına `[-0.000427, +0.000602, +0.000027, -0.031124, -0.002800]`; ortalama **-0.006744**, sample SD **0.013690**. Farkın işareti seed'ler arasında tutarlı değildir. Beş seed üzerindeki fark betimleyicidir; üstünlük veya anlamlılık kanıtı değildir.

## Koşu arşivi ve hata kaydı

Seed 31415'in ilk ayrı attempt'i `results/supervisor_revision/e2_five_seed_federated/seed31415/` altında FAILED olarak korunmuştur. İki kolun model çalışması ve test değerlendirmesi tamamlanmış, fakat kök özet yazımı legacy locality metadata'sındaki kullanılmayan `dp_epsilon=Infinity` nedeniyle strict JSON serialization aşamasında hata vermiştir. Bu klasör beş-seed özetine dahil edilmedi. Attempt02 yeni output yolunda baştan çalıştırıldı; resume/overwrite yapılmadı. Dedicated driver yalnız bu unused locality alanını JSON `null` olarak kodlar, diğer non-finite değerleri reddeder. Seed 27182 attempt01 başarıyla tamamlandı.

Seed 42 tarihî E2 Attempt02 arşivindeki selected round 5 checkpoint eksikliği geçmiş arşiv için hâlâ geçerlidir. Bu rapor geçmiş dosyayı onarmıyor. Ayrı seed42 checkpoint revalidation kanıtı `SUPERVISOR_REVISION/E2_CHECKPOINT_REPRODUCIBILITY_FIX.md` içinde kayıtlıdır.

## Sınırlamalar

Beş seed aynı CICIoT2023 havuzundan türetilmiştir; bağımsız veri kümeleri değildir. Rare-Class quota örneklemesi doğal prevalansı temsil etmez. Yeni seed'ler mevcut eski üç seed'den farklı sampled train identity'leri kullanır; eşdeğerlik protokol ve boyut/işlem düzeyindedir, birebir aynı örneklerde eşleştirme değildir. Her seed'de tek eğitim koşusu vardır. Sonuçlar tanımlayıcıdır; genellenebilir üstünlük, nedensellik veya istatistiksel anlamlılık çıkarımı yapılmaz. `fed_class_noise` adı gerçek kuantum cihaz gürültüsü anlamına gelmez.
