# E2 Clean Multi-Seed Readiness Report

**Karar:** Seed 123 ve seed 2026 için E2 clean runner hazırlığı **READY**. Bu rapor bir readiness/preflight kaydıdır; E2 modeli, merkezi SVC, kuantum kernel veya Nyström landmarkları çalıştırılmamıştır.

## 1. Seed 42 referans protokolü

Seed 42 Attempt02 arşivi salt okunur referans olarak kullanıldı. Oradaki deney koşusu tekrar çalıştırılmadı. Yeni iki koşu için aynı yöntem ve hiperparametreler korundu:

| Ayar | Değer |
|---|---|
| Protokol ve örnek boyutları | Rare-Class Clean; train 600, validation 1.000, test 5.000 |
| İstemciler / partition | 3; sınıf-tabakalı IID; Dirichlet alpha kullanılmıyor |
| Round / katılım | En fazla 5 round; her round 3/3 istemci |
| Nyström | Rank 16, kernel subsample 64, synthetic landmark kaynağı |
| Federatif optimizer | SGD; learning rate 0,20; 3 local epoch; regularization 0,20; Crammer–Singer |
| Aggregation kolları | `fed_sample`, `fed_class_noise` |
| Merkezi kontrol | Rank-16 Nyström dönüşümü üzerinde precomputed-kernel SVC, C=5, balanced class weights |
| Model/checkpoint seçimi | Validation fixed-9 Macro-F1; eşitlikte validation Balanced Accuracy; kalan eşitlikte önceki round |
| Quantum kernel | Sabit 4-kübit fidelity kernel; readout/diğer kuantum gürültüsü kapalı |
| Privacy etiketi | `locality`; DP veya secure aggregation garantisi değildir |

Merkezi SVC ile federatif SGD farklı optimizasyon hedefleri/çözücüleri kullanır. E2 karşılaştırması bu farkı ortadan kaldırmaz. Nyström, synthetic landmark ve kernel hesapları yalnızca daha sonraki açık `--execute` çağrısında başlayacaktır.

## 2. Seed 123 hazırlık sonucu

**READY — `PREFLIGHT_VALIDATED_NOT_RUN`.** Clean E1 seed 123 manifesti `COMPLETED` durumunda. E2 clean train/validation/test artifact’leri E1 run manifestindeki SHA-256 değerleriyle eşleşti; boyutlar 600×46 / 1.000×46 / 5.000×46 ve bütün split çiftlerinde içerik overlap’i sıfır.

| Kimlik | Değer |
|---|---|
| E1 clean manifest SHA-256 | `ea163e7353ba13abc5d1ee486baa19b445c9ea580660474c9cc2013e954dc29d` |
| Train NPZ SHA-256 | `91bfaccc58a5f8f01ec59f088ab3e76078dfc97b11a3af211d4a7eec54677661` |
| Validation NPZ SHA-256 | `20da08e5513943b558695f7477dcc27b721ad3e33eb1277e275cb6450759662e` |
| Test NPZ SHA-256 | `1293b6abb5ccd9e15afa86adf9da9f7c02d3a941b2a4ab6fac9480453a34ae44` |
| Preprocessor SHA-256 | `fe9b5ee655c075f4c60dc7c6e3bbceabee59f27de1d7364694483cbeaf14b6d6` |
| E2 config SHA-256 | `feac9b6ab41b2720a430e035d992c00640c8d7370c86e9513275ef91c28f39cc` |
| Önerilen output | `results/clean_revalidation/e2_rare_seed123` — mevcut değil |

Sınıf sırası dokuz sınıflı sabit taxonomy ile aynı. Train / validation / test destekleri sırasıyla Benign 10/20/100, DDoS 356/546/2.825, DoS 64/94/501, Mirai 30/60/300, Recon 50/100/453, Spoofing 20/40/200, Web 50/100/433, BruteForce 10/20/100 ve Malware 10/20/88.

## 3. Seed 2026 hazırlık sonucu

**READY — `PREFLIGHT_VALIDATED_NOT_RUN`.** E1 clean seed 2026 manifesti `COMPLETED` durumunda. E2 clean train/validation/test artifact’leri E1 run manifestindeki SHA-256 değerleriyle eşleşti; boyutlar 600×46 / 1.000×46 / 5.000×46 ve bütün split çiftlerinde içerik overlap’i sıfır.

| Kimlik | Değer |
|---|---|
| E1 clean manifest SHA-256 | `ad842c3da5c30dff133cfca16321bae97227bf296c0ab43a22c723f3fd034778` |
| Train NPZ SHA-256 | `b7c2f9682adc6830dfae001db9483c356febe9786fcf2c9a2a6f75047c8cfa62` |
| Validation NPZ SHA-256 | `96857f8ad72c52712c7417116d727105b1a1622b95b4c98b54b1416f56602a2d` |
| Test NPZ SHA-256 | `f4ec10c7929df5597e779505e1fe78d3393e2af7a7e1bae0fdbf122fb6d09046` |
| Preprocessor SHA-256 | `db9ce7b6f2cb06526cd952855a75e8ef986788c800f5bdda4cab63d63bb7136d` |
| E2 config SHA-256 | `8b7a835b4404ff98026d9c7350d62287d3b63de8dc5033d931d2cb7512979756` |
| Önerilen output | `results/clean_revalidation/e2_rare_seed2026` — mevcut değil |

Sınıf sırası ve destekleri seed 123 tablosundaki değerlerle eşleşti. Seed’ler aynı kaynak havuzundan örneklenmiştir; bağımsız veri kümeleri veya olay düzeyinde bağımsız tekrarlar değildir.

## 4. E1 artifact ve preprocessing eşleşmesi

İki seed için E2 preflight şu kontrolleri yaptı: clean sampling manifesti ve kaynak CSV fingerprint’leri, her NPZ dosya SHA-256’sı, ordered feature schema, örnek fingerprint’leri, sınıf sırası/destekleri, split ayrıklığı ve E1 run-manifest eşleşmesi. Kaynak veri fingerprint’leri iki seed’de aynıdır; seed’e göre değişenler temiz örnek artifact’leridir.

Her seed için ayrıca bağımsız preprocessing-only doğrulaması yapıldı. E1 manifestindeki ayarlarla `GlobalPreprocessor`, yalnız ilgili 600 satırlık train splitinde yeniden fit edildi. Kaydedilmiş E1 preprocessor SHA-256’sı yeniden üretildi ve train/validation/test üzerinde yalnızca `transform` uygulandı:

| Seed | PCA random state | Açı üst sınırı | Yeni fit SHA-256 = E1 mi? | Train/Val/Test dönüşümleri bit-eşit mi? |
|---:|---:|---:|---|---|
| 123 | 42 | 3.14159265358979 | Evet | Evet / Evet / Evet |
| 2026 | 42 | 3.14159265358979 | Evet | Evet / Evet / Evet |

PCA random state 42 olarak tutuldu; çünkü her seed’in E1 referans preprocessing artifact’ini tam olarak yeniden üretmek gerekiyor. Bu random state, modelin/partition’ın genel seed’i değildir. Partition, sentetik landmark ve federatif initialization, SVC ve E2 rastgele akışı 123 veya 2026 seed’ini kullanır. E2 `--execute` sırasında preprocessing yeniden fit edilecek ve E1’in seed’e özgü hash’iyle tam eşitlik koşul olarak tekrar denetlenecektir.

## 5. Partition ve eşleşen aggregation kolları

`iid_partition_indices` doğrudan run seed’iyle çağrılır. Aynı seed için partition deterministik; seed 123 ve 2026 partition hash’leri farklıdır. Her iki partition tüm 600 train satırını tam bir kez atar; istemci büyüklükleri 204/200/196’dır. Sınıf-tabakalı IID algoritmasının remainder dağılımı nedeniyle istemci destekleri iki seed’de aynı sayılarda olabilir; satır-index partition hash’leri farklıdır.

İcra yolunda her aggregation kolundan önce Python ve NumPy RNG’leri aynı run seed’ine sıfırlanır. Aynı train/validation/test temsili ve partition kullanılır; ortak sentetik landmark/Nyström provenance ve başlangıç state hash’leri yürütme sırasında karşılaştırılır. Mevcut doğrulama bunların kod yolunu ve deterministik partition’ı doğrular; modeller çalıştırılmadığı için gerçek landmark/state hash eşleşmesi henüz ölçülmüş değildir.

## 6. Kalıcı validation checkpoint’i

Yalnız yeni clean E2 seed’lerinde kullanılan seçenekli checkpoint yolu eklendi. Federasyon fonksiyonunun varsayılanı `best_checkpoint_path=None`; önceki runner/caller davranışı ve kayıt şeması bu nedenle korunur. Clean runner her aggregation kolu için validation iyileştiğinde atomik biçimde `selected_validation_checkpoint.pkl` yazar. Seçilen round/state, validation Macro-F1 ve BA, federatif config, dataset fingerprint, E1/clean manifest ve config hash’leri, partition hash’leri, landmark ve Nyström hash’leri checkpoint’e bağlanır.

Test değerlendirmesine geçildiğinde checkpoint’in round ve state hash’i tekrar doğrulanır; final testte kullanılan global state hash’i seçilmiş checkpoint state hash’iyle eşleşmezse run başarısız olur. Checkpoint SHA-256’sı üst E2 run manifestine yazılır. Kayıt, test metriğinden bağımsız olarak validation karşılaştırması anında gerçekleşir. Seed 42 Attempt02’nin ayrı checkpoint eksikliği geriye dönük doldurulmadı veya arşiv değiştirilmedi.

## 7. Güvenlik, cache ve output izolasyonu

- E2 seed 42 attempt02 salt okunur referanstır; seed 42 için execute reddedilir.
- Yalnız allowlist’teki seed 123/2026 config-output çiftleri kabul edilir; seed, config ve output uyuşmazlığı fail-closed reddedilir.
- Var olan output dizini varsa runner çalışmayı reddeder.
- Dry-run çıktı klasörü oluşturmadı. Son kontrollerde iki yeni output yolu da mevcut değil.
- CSV fallback, legacy sampling/cache, `resume_from` veya tarihî checkpoint yüklemesi yoktur.
- İlk FAILED E2 klasörü hâlâ FAILED; seed 42 Attempt02 hâlâ COMPLETED; hiçbirine yazılmadı.
- Bu sistem tek süreçli simülasyondur. `locality`, gerçek process isolation, secure aggregation veya Differential Privacy garantisi değildir.

## 8. Kod değişiklikleri ve testler

Minimum değişiklikler:

- `src/clean_e2_runner.py`: seed’e göre config/output/E1 manifest allowlist’i, seed 42 execute kilidi, seed’e özgü partition ve preprocessing hash doğrulaması, preprocessor transform-only kontrolü, checkpoint provenance/hash doğrulaması.
- `src/federation.py`: çağıranın açıkça istediği durumda atomik validation checkpoint kaydı ve seçilmiş state/test state hash raporlaması. Varsayılan argüman `None`; legacy davranış korunur.
- `configs/e2_clean_rare_seed123_reference.yaml`, `configs/e2_clean_rare_seed2026_reference.yaml`: seed’e göre sabitlenmiş yeni yapılandırmalar.
- `tests/test_clean_e2_runner.py`, `tests/test_clean_e2_preprocessing_identity.py`: seed allowlist, seed-spesifik partition tekrarlanabilirliği, checkpoint persistence/provenance, fail-closed koşullar ve dry-run kontrolleri.

| Doğrulama | Sonuç |
|---|---:|
| Python `py_compile` — değişen Python dosyaları | PASS |
| Odaklı clean E2 testleri | **31 passed** |
| Tam `pytest tests -q` | **217 passed, 1 warning** (74.01 s) |
| Uyarı | scikit-learn: `y_pred contains classes not in y_true`; mevcut sınıflandırma metriği testinde uyarı, hata değil |
| Seed 123 dry-run | **PASS**, `PREFLIGHT_VALIDATED_NOT_RUN` |
| Seed 2026 dry-run | **PASS**, `PREFLIGHT_VALIDATED_NOT_RUN` |

Dry-run’lar source CSV ve artifact hash’lerini, config/protocol uyumunu, E1 manifest ve preprocessing eşleşmesini, split overlap’i, sınıf desteklerini, partition bütünlüğünü, cache/output güvenliğini ve komut satırını doğruladı. Her ikisinde `training_started=false`, `legacy_cache_used=false`, `output_exists=false`. Dry-run içinde model eğitimi, SVC fit, quantum-kernel değerlendirmesi veya Nyström landmark üretimi yapılmadı. Ayrı preprocessing-only doğrulama dışında hiçbir execute işi yapılmadı.

## 9. Readiness değerlendirmesi

| Kriter | Durum | Kapsam |
|---|---|---|
| Seed 123 config, E1 data ve preprocessing kimliği | **PASS** | SHA-256 ve dönüşümler doğrulandı |
| Seed 2026 config, E1 data ve preprocessing kimliği | **PASS** | SHA-256 ve dönüşümler doğrulandı |
| Seed’e bağlı IID partition | **PASS** | Deterministik ve seedler arasında farklı |
| Checkpoint persistence kodu | **PASS (unit-tested)** | Gerçek eğitimde entegrasyon henüz çalıştırılmadı |
| Dry-run, cache/output fail-closed ve regression | **PASS** | 31 odaklı, 217 tam test; iki gerçek clean preflight |
| Seed 123/2026 model performansı | **NOT RUN** | Bu görevde bilerek eğitim başlatılmadı |
| Gerçek checkpoint + final test state birlikteliği | **NOT RUN** | Execute sırasında manifest/state hash kontrolü uygulanacak |

**Seed 123: READY. Seed 2026: READY.** READY, yalnız ayrı ve açıkça istenen `--execute` çağrısına hazırlığın başarılı olduğunu ifade eder; deney sonuçlarının varlığı anlamına gelmez.

## 10. Doğrulanmış çalıştırma komutları

Bu komutlar dry-run çıktısından doğrulandı; **bu görevde çalıştırılmadı**:

```powershell
.\.venv-py310\Scripts\python.exe scripts/run_clean_e2_pilot.py --config configs/e2_clean_rare_seed123_reference.yaml --seed 123 --output results/clean_revalidation/e2_rare_seed123 --execute
```

```powershell
.\.venv-py310\Scripts\python.exe scripts/run_clean_e2_pilot.py --config configs/e2_clean_rare_seed2026_reference.yaml --seed 2026 --output results/clean_revalidation/e2_rare_seed2026 --execute
```

## 11. Bilimsel sınırlamalar

- E2 seed 123/2026 utility sonuçları henüz yoktur; seed 42 tek clean E2 seed olmaya devam eder.
- Sınıf-tabakalı IID partition Non-IID/Dirichlet davranışını doğrulamaz.
- İki seed aynı kaynak veri havuzundadır; event ID yokluğu fiziksel olay bağımsızlığını kanıtlamaz.
- Merkezi SVC ve federatif SGD’nin optimizasyonları farklıdır; skor farkı saf federasyon etkisi değildir.
- Sabit simüle edilmiş quantum fidelity kernel ve synthetic Nyström landmark kullanılır; gerçek kuantum donanımı veya fiziksel dağıtık istemciler yoktur.
- Checkpoint ve local split test raporları formal uçtan uca DP veya secure aggregation sağlamaz.

**Sonuç:** Ortak clean runner, seed 123 ve 2026 için READY. Her iki koşuda da gerçek model eğitimi başlatılmadan duruldu.
