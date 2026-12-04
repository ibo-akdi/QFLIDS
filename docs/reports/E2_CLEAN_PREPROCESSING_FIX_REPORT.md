# E2 Clean Preprocessing Identity Fix

**Tarih:** 28 Ekim 2026. **Karar: READY — yalnızca E2 Rare-Class Clean seed 42 / attempt02 için hazırlık.** Gerçek E2 `--execute` komutu çalıştırılmadı. Merkezi SVC veya federatif model eğitimi, quantum kernel hesabı ve Nyström landmark üretimi yapılmadı. İzin verilen bağımsız preprocessing kontrolünde yalnızca train üzerinde scaler/PCA fit edildi; validation ve test sadece transform edildi.

## 1. Hatanın gerçek nedeni

Önceki koşu `results/clean_revalidation/e2_rare_seed42/run_manifest.json` içinde `FAILED` durumundadır. Nedeni, E1'in `angle_range_max=3.14159265358979` değerine karşılık E2 v1 konfigürasyonunun `3.141592653589793` kullanmasıdır. Önceki runner yaklaşık eşitlik (`np.isclose`) ile bu farkı konfigürasyon aşamasında kabul etmiş; sonrasında haklı olarak tam preprocessing dosyası SHA-256 eşitliği istemiştir. Dry-run fit yapmadığı için bu ikinci kontrol ilk defa gerçek execute akışında devreye girmiştir.

Bu incelemede yalnızca hash farkına dayanılmadı. İki kayıtlı nesnenin 44 durum alanı karşılaştırıldı ve aynı temiz NPZ verileri her iki nesneyle dönüştürüldü. Dört alan farklıdır: `angle_max`, `angle_scaler.feature_range`, `angle_scaler.scale_`, `angle_scaler.min_`. Böylece farkın yalnızca serialization temsilinden kaynaklanmadığı; küçük fakat ölçülebilir dönüşüm farkı da bulunduğu doğrulandı. Bu farkın model başarımına etkisi ölçülmedi ve önemsiz olduğu varsayılmadı.

## 2. E1 ve FAILED E2 preprocessing nesneleri

Kaynaklar: E1 ve FAILED E2 dizinlerindeki `data/preprocessor.pkl`, iki `run_manifest.json`, `src/data_pipeline.py` içindeki `GlobalPreprocessor`, `src/clean_e1_runner.py` ve `src/clean_e2_runner.py` fit/save akışları. Alan bazında tam kayıt: `results/clean_revalidation/e2_preprocessing_identity_check/baseline_comparison.json` ve `fixed_comparison.json`.

| Kontrol | E1 ile FAILED E2 karşılaştırması |
|---|---|
| Nesne sınıfı / serialization | İkisi de `src.data_pipeline.GlobalPreprocessor`; pickle protocol 4; `pickle.dump(self, f)` |
| Ham özellik sayısı / sıralama | 46; aynı NPZ SHA-256'ları ve tüm splitlerde aynı sıralı özellik adları |
| Sabit sütun maskesi | Aynı; sıfır tabanlı indeksler `[6, 12, 13, 21, 22, 23, 25, 28]`; 38 sütun kalıyor |
| RobustScaler parametreleri | Aynı: centering/scaling açık, quantile range `(25,75)`, unit variance kapalı |
| RobustScaler fitted center/scale | Dizi boyutları, veri tipleri ve baytları aynı |
| PCA parametreleri | Aynı: 4 bileşen, random state 42, whiten kapalı, solver `auto`; gerçekleşen solver `covariance_eigh` |
| PCA fitted components, mean, explained variance, explained variance ratio, singular values | Birebir / bit düzeyinde eşit; diğer kayıtlı PCA durumları da eşit |
| PCA train desteği | İkisinde 600; 38 giriş özelliği, 4 çıkış bileşeni |
| MinMaxScaler parametreleri | `copy=True`, `clip=True` aynı; feature range üst sınırı farklı |
| MinMaxScaler data_min_, data_max_, data_range_ | Bit düzeyinde eşit |
| MinMaxScaler scale_ | Maksimum mutlak fark `4.336808689942018e-18` |
| MinMaxScaler min_ | Maksimum mutlak fark `1.7763568394002505e-15` |
| Üst açı sınırı | E1 `3.14159265358979`; FAILED E2 `3.141592653589793` |
| Seed / PCA random state | 42 / 42; aynı |

Preprocessing pickle dosyası özellik adlarını kendi içinde taşımıyor. Sütun sırası eşleşmesi, aynı temiz NPZ artifact'leri ve bunların sıralı şeması üzerinden doğrulandı; pickle'ın tek başına şema kimliği kanıtladığı iddia edilmiyor.

E1, FAILED E2 ve bu doğrulama ortamındaki ortak preprocessing bağımlılıkları aynı: Python **3.10.0**, NumPy **2.2.6**, scikit-learn **1.7.2**, pandas **2.3.3**, PyYAML **6.0.3**; PennyLane **0.42.3** de kayıtlıdır, ancak bu kontrolde kernel çalıştırılmadı. E1 manifestinde ayrıca LightGBM/XGBoost bulunması preprocessing farkı değildir. Sürüm karşılaştırması iki koşu manifestine ve mevcut ortamın paket metadata'sına dayanır.

## 3. Aynı veriler üzerindeki dönüşüm karşılaştırması

Kaynak splitler: `results/clean_data_validation/rare_class/seed_42/{train,validation,test}.npz`. Her iki eski nesne ile sadece `transform` çağrıldı. Her iki sonuç da float64; NaN/Inf yok. Toleranslar tanısal karşılaştırma içindir; runner'ın hash güvenlik politikasının yerine kullanılmadı.

| Split | E1 / FAILED E2 şekli | Maksimum mutlak fark | Ortalama mutlak fark | `atol=1e-14, rtol=0` | `atol=1e-15, rtol=0` | Bit eşitliği |
|---|---|---:|---:|---|---|---|
| Train | 600×4 / 600×4 | 3.552713678800501e-15 | 8.486234718413366e-16 | Evet | Hayır | Hayır |
| Validation | 1000×4 / 1000×4 | 3.552713678800501e-15 | 8.626628057728514e-16 | Evet | Hayır | Hayır |
| Test | 5000×4 / 5000×4 | 3.552713678800501e-15 | 8.504347833587778e-16 | Evet | Hayır | Hayır |

Eski nesneler `1e-14` toleransı altında sayısal olarak yakın, fakat tam olarak aynı dönüşümü üretmiyor. Yeni v2 nesnesi için aşağıdaki doğrulama tam eşitlik sağlamıştır.

## 4. Yapılan minimum düzeltme

- Yeni `configs/e2_clean_rare_seed42_reference_v2.yaml` oluşturuldu. V1 ile tek içerik değişikliği `angle_range_max: 3.14159265358979`; diğer bütün alanlar aynı. Eski YAML ve FAILED koşunun snapshot'ı değiştirilmedi.
- `src/clean_e2_runner.py` yeni çalışma için yalnızca v2 YAML ve `results/clean_revalidation/e2_rare_seed42_attempt02/` çiftini kabul ediyor. V1 dosyası arşiv kaynağı olarak korunuyor; yeniden execute için kabul edilmiyor.
- Açı sınırı kontrolü yaklaşık eşitlikten E1'in tam değerine eşitlik kontrolüne geçirildi. PCA random state ve preprocessing mode da sabitlendi. E1 run manifestindeki preprocessing ayarlarıyla uyuşmazlık preflight aşamasında reddediliyor.
- Tam dosya SHA-256 güvenlik kontrolü korunarak test edilebilir `validate_preprocessing_hash` yardımcısına taşındı. Eksik veya farklı hash hâlâ hata üretir; toleransla otomatik kabul yoktur.
- Attempt kimliği manifestte `E2_rare_class_clean_seed42_reference_attempt02` oldu. V1 ve v2 config hash'leri ayrı kaydediliyor. Dry-run'ın önerdiği komut yeni config/output çiftini gösteriyor.
- Yeni odaklı test dosyası `tests/test_clean_e2_preprocessing_identity.py` eklendi. `src/data_pipeline.py`, `src/clean_e1_runner.py`, federatif optimizer/aggregation, quantum kernel ve mevcut deney sonuçları değiştirilmedi.

İstemci sayısı 3, sınıf-tabakalı IID partition, rank 16, subsample 64, LR 0.20, local epochs 3, maximum rounds 5, regularization 0.2, iki aggregation kolu ve validation checkpoint kuralı korunmuştur. Tek düzeltilen bilimsel giriş parametresi açı üst sınırının E1'deki tam temsilidir. Aynı açı sınırı mevcut kodda sentetik landmark üretim aralığına da aktarılır; landmark algoritması veya rank değiştirilmemiştir.

## 5. Konfigürasyon SHA-256 değerleri

| Dosya | SHA-256 |
|---|---|
| `configs/e2_clean_rare_seed42_reference.yaml` — korunan v1 | `283e4f90112e2a3e5ce6be612b5a31339630e34d2aff6502d76427f75f034a55` |
| `configs/e2_clean_rare_seed42_reference_v2.yaml` — yeni | `8d3d3f375f2d5ed58fa82e5470957881137c1ca9d3212f6d9d70e86da28ef040` |

## 6. Yeni preprocessing hash doğrulaması

Gerçek execute çağrılmadan, izole doğrulama alanında v2 parametreleriyle yeni bir `GlobalPreprocessor` oluşturuldu. Mevcut loader'ın aynı fit/save fonksiyonları kullanılarak yalnızca temiz train verisinde fit edildi. Nesne `results/clean_revalidation/e2_preprocessing_identity_check/refitted_v2_preprocessor.pkl` dosyasına kaydedildi; bu dosya bir E2 model koşusu veya runner cache'i değildir. Gelecekteki execute akışı preprocessing'i yeniden fit edecek ve hash'i tekrar denetleyecektir.

| Artifact | SHA-256 | E1 ile eşleşme |
|---|---|---|
| E1 referansı | `eeb9e61955c470e70157e6cb5c5920f3bbefe00c56da22c2f344e2fc2f4d1644` | Referans |
| FAILED E2 v1 | `a4a087a98d43269b5fda746c4da97aae9e74e7db2b1a01c8c8422ae0415301df` | Hayır |
| İzole v2 yeniden fit | `eeb9e61955c470e70157e6cb5c5920f3bbefe00c56da22c2f344e2fc2f4d1644` | **PASS — tam eşleşme** |

Yeni nesnenin karşılaştırılan 44 durum alanının tamamı E1 ile eşittir. Yeni train, validation ve test dönüşümlerinde maksimum/ortalama mutlak fark **0**, şekiller sırasıyla **600×4 / 1000×4 / 5000×4**, NaN/Inf **0**, bit eşitliği **evet**. Serialization kaynaklı farklı hash senaryosu oluşmadığı için alternatif bir güvenlik politikası gerekmemiştir; mevcut politika gevşetilmemiştir.

## 7. FAILED arşivinin ve E1'in korunması

İşlem başında alınan `protected_before.json` ile test ve dry-run sonrasında alınan `preservation_after.json` karşılaştırıldı. E1 clean seed-42 arşivi, FAILED E2 arşivi, clean rare-class seed-42 veri paketi ve iki eski kaynak YAML dahil toplam **26 dosyanın** dosya listesi, boyutu, SHA-256'sı ve son değişiklik zamanı (`mtime_ns`) aynı kaldı. Değişen dosya listesi boştur. FAILED manifestinin durumu hâlâ `FAILED`.

Bu kanıt belirtilen dosyaların korunmasına ilişkindir; tüm proje için yeni bir kapsamlı denetim iddiası değildir. Önceki readiness ve başarısızlık raporları da tarihsel kayıt olarak korunmuştur; güncel hazırlık kararı bu rapordadır.

## 8. Yeni output izolasyonu

Tek yeni deney hedefi `results/clean_revalidation/e2_rare_seed42_attempt02/` olarak sabitlendi. Eski FAILED klasörü, diğer çıktı yolları ve var olan yeni çıktı klasörü reddedilir. Dry-run sonrasında **attempt02 mevcut değil**. Bu görevdeki teşhis dosyaları ayrı `e2_preprocessing_identity_check/` alanında tutulmuştur; gerçek koşu manifesti veya başarı metriği oluşturulmamıştır.

## 9. Odaklı testler

Komut:

```powershell
.\.venv-py310\Scripts\python.exe -m pytest tests/test_clean_e2_runner.py tests/test_clean_e2_preprocessing_identity.py -q
```

**28 passed in 18.68s.** Önceki 18 test ve 10 yeni test vakası: yalnızca angle upper bound değişikliği; yakın fakat yanlış bound/PCA seed/preprocessing mode reddi; E1 snapshot eşleştirmesi; sentetik veride fitted scaler/PCA/dönüşüm/hash eşitliği; sayısal olarak eşdeğer fakat serialization farklı nesnenin hash kontrolünde reddi; V1/FAILED yolunun korunması; v2 dry-run sırasında scaler/SVC fit, kernel ve landmark çağrılarına kesin engel. Sonuncu test gerçek CLI doğrulama yolunu, model/veri üretmeden sentetik metadata ile yürütür.

## 10. Tam regresyon

```powershell
.\.venv-py310\Scripts\python.exe -m pytest tests -q
```

**214 passed, 1 warning in 101.10s.** Uyarı, `tests/test_federation_calibration.py::test_multiclass_metrics_include_predicted_only_classes_and_fixed_label_fpr` testinde scikit-learn'ün `y_pred contains classes not in y_true` mesajıdır. Başarısız test yoktur. Bu sayılar bu görevdeki son kod durumunda gerçekten çalıştırılan testlere aittir.

## 11. Güvenli dry-run sonucu

```powershell
.\.venv-py310\Scripts\python.exe scripts/run_clean_e2_pilot.py --config configs/e2_clean_rare_seed42_reference_v2.yaml --seed 42 --output results/clean_revalidation/e2_rare_seed42_attempt02 --dry-run
```

**PASS; exit code 0; `PREFLIGHT_VALIDATED_NOT_RUN`.** Kaynak CSV SHA-256'ları, temiz NPZ hash'leri, clean manifest ve E1 veri eşleşmesi doğrulandı. Boyutlar 600/1000/5000; üç split çiftinde overlap sıfır; Malware test desteği 88. İstemciler 204/200/196 örnek kullanacak. `legacy_cache_used=false`, `output_exists=false`, `training_started=false`. Dry-run preprocessing fit etmedi; bu rapordaki hash eşleşmesi ayrıca yürütülen preprocessing-only kontrolden gelir.

Gerçek stdout/stderr `e2_preprocessing_identity_check/dry_run.stdout.txt` ve `dry_run.stderr.txt` dosyalarındadır. `verify_preprocessing.py` teşhis işlemlerini kaydeder; baseline/fixed karşılaştırma JSON'ları ve koruma envanterleri sayısal kanıtı sağlar.

## 12. PASS / PARTIAL / FAIL değerlendirmesi

| Gereksinim | Sonuç | Kanıt |
|---|---|---|
| Eski uyuşmazlığın nesne ve dönüşüm düzeyinde açıklanması | PASS | Yalnızca dört farklı durum alanı; üç splitte ölçülen farklar |
| V2 değişikliğinin yalnızca açı sınırı olması | PASS | YAML eşitlik regresyon testi; iki ayrı config hash'i |
| Yeni preprocessing'in E1 ile tam dosya hash eşitliği | PASS | Yeniden fit edilen nesnenin SHA-256'sı E1 ile aynı |
| Yeni fitted durum ve dönüşümlerin birebir eşitliği | PASS | 44 durum alanı; tüm splitlerde bit eşitliği |
| Hash kontrolünün korunması / yanlış config reddi | PASS | Kesin eşitlik kapısı ve reddetme testleri |
| FAILED/E1/veri dosyalarının korunması | PASS | 26 dosyada liste, boyut, hash ve mtime eşleşmesi |
| Yeni output izolasyonu ve güvenli dry-run | PASS | Attempt02 oluşturulmadı; eski yollar reddediliyor |
| Odaklı ve tam regresyon | PASS | 28 odaklı; 214 toplam |
| E2 model performansı / gerçek execute tamamlanması | ÇALIŞTIRILMADI | Bu aşamanın kapsamı dışında; başarı iddiası yok |

Önceki v1 preprocessing için tam eşitlik **FAIL**, `1e-14` toleransında yakınlık **PASS** olarak ayrı değerlendirilmiştir. Yeni v2 için herhangi bir tolerans istisnasına veya PARTIAL hash kabulüne gerek kalmamıştır.

## 13. READY / NOT READY kararı

**E2 READY — v2, seed 42, attempt02.** Bu karar preprocessing uyuşmazlığının giderildiği, güvenlik kapılarının korunduğu, testlerin ve dry-run'ın geçtiği anlamına gelir. Diğer gerçek çalışma aşamalarının çalıştırılmış veya sorunsuz tamamlanmış olduğu anlamına gelmez. Mevcut ortam ve artifact'ler değişirse runner kontrollerini yeniden uygular. Bu aşamada hiçbir gerçek model eğitimi, kernel veya Nyström hesabı başlatılmadı.

## 14. Doğrulanmış yeni çalıştırma komutu

Aşağıdaki komut v2 dry-run tarafından üretildi ve CLI/config/output doğrulaması geçti. **Bu görevde çalıştırılmadı.** Proje kökünden kullanılacak komut:

```powershell
.\.venv-py310\Scripts\python.exe scripts/run_clean_e2_pilot.py --config configs/e2_clean_rare_seed42_reference_v2.yaml --seed 42 --output results/clean_revalidation/e2_rare_seed42_attempt02 --execute
```

Çalışma bu hazırlık aşamasında durduruldu; diğer seed veya deneylere geçilmedi.
