# E2 Clean Seed 123 Checkpoint Şema Düzeltme Raporu

**Karar: Seed 123 yeni deneme için READY (dry-run doğrulandı); gerçek eğitim bu görevde başlatılmadı.** Seed 123’in önceki denemesi `FAILED` olarak korunur. Seed 2026 çalıştırılmadı.

## 1. Gerçek hata nedeni

Başarısız denemenin stack trace’i `src/clean_e2_runner.py` içindeki checkpoint doğrulaması sırasında `KeyError: 'dataset_fingerprint_sha256'` gösterdi. Kaynak kodu karşılaştırması kök nedeni doğruladı:

- `run_federated_experiment()` sonuç sözlüğü; round kayıtları, validation seçimi, test metrikleri, iletişim/süre alanları ve checkpoint için seçilmiş/test edilmiş model-state hash’lerini döndürüyor. `dataset_fingerprint_sha256` bu sözlüğün alanı değil.
- Aynı fonksiyonun yazdığı `experiment_manifest.json`, `dataset_fingerprint_sha256` alanının yetkili kaynağıdır. Bu fingerprint; kodda sırayla birleştirilen train/validation/test kodlanmış özellik ve etiket dizileri, varsa calibration dizisi ve istemci train özellik/etiket dizilerinin şekil, dtype ve bayt içeriklerinden türetilir. Clean NPZ dosya hash’i, E1 manifest hash’i ve preprocessing hash’iyle aynı kavram değildir.
- Runner yanlışlıkla `result["dataset_fingerprint_sha256"]` okumuş; doğru şema adaptasyonu, metot manifestinden okumak ve varsa result’ta yinelenen alanla çapraz kontrol etmektir.

İncelenen gerçek dönüş sözleşmesinde başka bir zorunlu alan adı uyuşmazlığı tespit edilmedi. Validator kontrolleri kaldırılmadı. Artık eksik, biçimsiz veya çelişen fingerprint açıklayıcı `PreflightError` üretir.

## 2. Önceki başarısız koşunun checkpoint denetimi

Başarısız `results/clean_revalidation/e2_rare_seed123/` arşivi salt okunur incelendi. Checkpoint pickle dosyası başarıyla açıldı. Arşiv kendi başına genel koşuyu COMPLETED yapmaz.

| Kontrol | Sonuç | Kanıt / kapsam |
|---|---|---|
| Checkpoint biçimi | PASS | Pickle sözlüğü; beklenen state, seçim, context ve provenance anahtarları mevcut. |
| Seçilen round | PASS | Checkpoint round 5; round kayıtlarında validation Macro-F1/BA en iyi değerleri round 5’te: 0.147884941 / 0.266595745. |
| Seçim metrikleri | PASS | Checkpoint değerleri round-5 validation kaydıyla eşleşiyor. |
| Model state hash’i | PASS (checkpoint içi) | Checkpoint hash’i `GlobalState.to_hash()` ile aynı (`737b6a77b3ac`) ve round-5 `hash_after` değeriyle eşleşiyor. Bu kısa state tanımlayıcısı SHA-256 dosya hash’i değildir. |
| Dataset fingerprint | PASS (manifest provenance eşleşmesi) | Checkpoint ve `fed_sample/experiment_manifest.json` aynı tam SHA-256 değerini taşıyor: `123a94e7bc3bd13c32acf2a535fd64d2d557714cd4b2d4dbc77b4071dea544e8`. |
| Partition fingerprint’leri | PASS | Checkpoint context’indeki üç partition SHA-256, üst run manifestindeki partition kayıtlarıyla eşleşiyor. |
| Landmark / Nyström transform | PASS | Checkpoint SHA-256’ları alt deney manifestiyle eşleşiyor; değerler sırasıyla `af6f27f920b5e9a3d836e866bf49d49b3fb46e63412f12ee022bf6b5173b69bf` ve `8b520a3dddd56d219d45d884ddf5684fb30e74e496ba25ce88145da2c21c7ac6`. |
| Config / seed / aggregation context | PASS | Seed 123, `fed_sample`, ve eski koşudaki config SHA-256 `feac9b6ab41b2720a430e035d992c00640c8d7370c86e9513275ef91c28f39cc` checkpoint context’iyle uyumlu. |
| Seçilmiş ve test edilmiş state karşılaştırması | PASS (çalışma anı kontrolü) | Stack trace, runner’ın eşitlik kontrolünü geçip sonraki satırdaki eksik dataset-key erişimine ulaştığını gösteriyor. Federasyon sonucu nesnesi bellekte iki hash’in eşit olduğunu kontrol etti. |
| Test state hash’inin kalıcı kaydı | NOT VERIFIABLE | Test metrik JSON’u ve başarısız üst manifest state hash değerlerini saklamıyor; işlem sonlandıktan sonra gerçek iki hash değeri geri alınamıyor. |
| Eksik/yanlış fingerprint testi | PASS (yeni birim testleri) | Eksik, geçersiz biçimli veya result/manifest arasında uyuşmayan fingerprint artık reddediliyor. |

Checkpoint dosyası SHA-256: `acf00dc868fa07f957787995ef7a7632c9be60d5d2e7e6ada97ae21f330ef92d`. Önceki parent manifest `FAILED` durumunda bırakıldı; bu rapor geçmiş çalışmanın başarısızlık durumunu değiştirmez.

## 3. Yapılan minimum düzeltme

`src/clean_e2_runner.py` içine açık şema adaptörü `resolve_checkpoint_dataset_fingerprint(result, experiment_manifest)` eklendi. Gerçek result şemasında alan yoksa dataset fingerprint yalnızca federatif alt manifestten alınır. Hash 64 hex karakter değilse hata verir; ileride result nesnesi aynı alanı döndürürse manifestle eşleşmesi zorunludur. Checkpoint validator bu doğrulanmış değeri kullanır.

Ek olarak seçilen checkpoint’in landmark ve Nyström transform hash’leri alt manifestle karşılaştırılıyor. Seçilmiş state ile test edilen state için fail-closed kontrol ayrı bir doğrulama fonksiyonuna alındı. Böylece round, validation metriği, state, dataset, seed/config context, partition, landmark ve dönüşüm doğrulamaları korunuyor ve test edilebilir.

## 4. Yeni config ve izole output

Yeni config: `configs/e2_clean_rare_seed123_reference_v2.yaml`  
Yeni output: `results/clean_revalidation/e2_rare_seed123_attempt02/`

| Config | SHA-256 | Değişiklik |
|---|---|---|
| Önceki config `e2_clean_rare_seed123_reference.yaml` | `feac9b6ab41b2720a430e035d992c00640c8d7370c86e9513275ef91c28f39cc` | Korundu; başarısız koşunun provenance kaydı |
| Yeni `e2_clean_rare_seed123_reference_v2.yaml` | `1779f53586265e68059cfD3a8afa5686121363e38952b14ba790b6de4bb6d0d8` | Yalnız YAML `name` alanı sürümlendi; seed/protokol/model değerleri aynı |

Eski FAILED output yolu `e2_rare_seed123` yeni config ile eşleşen allowlist’te değildir; testte bu yolun reddedildiği doğrulandı. Yeni output yolu allowlist’e eklendi, dry-run sonunda hâlâ oluşturulmamıştı. Tarihî cache ve resume kullanımı yine kapalıdır.

## 5. Değiştirilen dosyalar

- `src/clean_e2_runner.py` — seed 123 v2 config/output eşlemesi, manifest tabanlı dataset fingerprint çözümü ve checkpoint provenance doğrulamaları.
- `configs/e2_clean_rare_seed123_reference_v2.yaml` — yeni, sürümlenmiş ve önceki bilimsel parametreleri koruyan config.
- `tests/test_clean_e2_runner.py` — gerçek federasyon result/manifest şema sözleşmesi, bozuk/missing hash, checkpoint round/state/context/kernel provenance ve FAILED output reddi testleri.
- `tests/test_clean_e2_preprocessing_identity.py` — dry-run komutunun yeni sürümlü config/output yolunu ürettiği beklentisi güncellendi.

Model, optimizer, loss, aggregation, kernel, preprocessing ya da deney verileri değiştirilmedi. `src/federation.py` değiştirilmedi.

## 6. Doğrulamalar

| Kontrol | Sonuç |
|---|---:|
| Odaklı clean E2/preprocessing testleri | **34 passed** |
| Tam `pytest tests -q` | **220 passed, 1 warning** (71.60 s) |
| Uyarı | scikit-learn metriği, `y_pred` içinde gerçek etiketlerde olmayan sınıf bulunduğunu bildiriyor; test paketi başarılı. |
| Eski başarısız koşu artifact bütünlüğü | **15/15 dosya hash’i değişmedi** |
| Önceki FAILED output’uyla çalıştırma reddi | **PASS** |
| Yeni output dizini | Dry-run öncesi ve sonrası yok |
| Seed 123 dry-run | **PASS — `PREFLIGHT_VALIDATED_NOT_RUN`** |
| Model/kernel/landmark başlatılması | **Hayır**; dry-run `training_started=false`, kernel computation yapılmadı, landmark üretimi yalnız execute’a bırakıldı. |

Seed 123 dry-run; clean train/validation/test NPZ SHA’larını E1 referansıyla, preprocessing SHA’sını (`fe9b5ee655c075f4c60dc7c6e3bbceabee59f27de1d7364694483cbeaf14b6d6`), bit-eşit dönüşümleri, sınıf sırasını ve desteklerini, split overlap=0, partition hash’lerini, protokol parametrelerini ve output yokluğunu doğruladı.

### Eğitimsiz entegrasyon doğrulaması

Gerçek başarısız run’ın checkpoint pickle’ı salt okunur açıldı ve validator yeni schema adaptörüyle mevcut checkpoint + federatif experiment manifesti üzerinden başarıyla çalıştırıldı. Birim testleri gerçek federasyon fonksiyonunun kaynakta görülen dönüş sözleşmesini kullandı; fingerprint’in manifest kaynağından alınmasını, uyuşmazlıkların fail-closed reddini ve test state eşitlik kontrolünü doğruladı. **Düzeltilmiş runner’ın gerçek eğitim dönüş nesnesiyle uçtan uca execute entegrasyonu henüz çalıştırılmadı**; bu görevde eğitim başlatılmadığı için bu kontrol gerçek koşu olarak sunulmamaktadır.

## 7. PASS / PARTIAL / FAIL ve readiness

| Alan | Karar |
|---|---|
| Kök neden / sonuç schema ayrımı | PASS |
| Checkpoint’in kaydedilmiş veri ve model provenance’i | PASS; checkpoint ile kayıtlı manifestler arasında |
| Başarısız koşunun final test-state hash’ini sonradan raporlama | PARTIAL / NOT VERIFIABLE; önceki artifact’lerde kalıcı kayıt yok |
| Yeni schema adapter ve fail-closed testleri | PASS |
| Tam regresyon | PASS (220; 1 uyarı) |
| Clean artifact/preprocessing dry-run | PASS |
| Gerçek yeni Seed 123 deney sonucu | NOT RUN |
| Seed 2026 | NOT RUN |

**Seed 123: READY FOR A NEW AUTHORIZED ATTEMPT.** Bu karar preflight ve runner hazırlığı içindir, deney sonucunun tamamlandığı anlamına gelmez. Başarısız önceki dizin korunmalı; yeni deneme yalnız yeni `attempt02` dizinine yazılmalıdır.

Doğrulanmış komut (bu görevde çalıştırılmadı):

```powershell
.\.venv-py310\Scripts\python.exe scripts/run_clean_e2_pilot.py --config configs/e2_clean_rare_seed123_reference_v2.yaml --seed 123 --output results/clean_revalidation/e2_rare_seed123_attempt02 --execute
```

## 8. Kalan bilimsel sınırlamalar

- Seed 123’in önceki koşusu `FAILED` durumundadır; kısmi `fed_sample` metrikleri tamamlanmış üç-model sonucu olarak kullanılamaz. Seed 2026 için sonuç yoktur.
- Üç seed aynı kaynak CICIoT2023 havuzundan örneklenir; bunlar bağımsız veri kümeleri değildir ve fiziksel olay düzeyinde bağımsızlık kalıcı olay kimliği olmadan kanıtlanamaz.
- Merkezi Nyström SVC ile federatif SGD farklı optimizasyon yolları kullanır; skor farkı yalnız federasyona bağlanamaz.
- Çalışma tek süreçli yazılım simülasyonudur. `locality` güvenli toplulaştırma, gerçek process isolation veya uçtan uca Differential Privacy garantisi değildir.
- İletişim baytları simüle payload muhasebesidir; fiziksel ağ ölçümü değildir.

## 9. Kaynaklar

- Önceki hata kaydı: `E2_CLEAN_MULTISEED_EXECUTION_REPORT.md`
- Seed/config/protokol referansı: `E2_CLEAN_MULTISEED_READINESS_REPORT.md`
- Runner: `src/clean_e2_runner.py`
- Federatif dönüş ve manifest şeması: `src/federation.py`
- Önceki başarısız arşiv: `results/clean_revalidation/e2_rare_seed123/`
- Yeni dry-run: `configs/e2_clean_rare_seed123_reference_v2.yaml` ve allowlist output yolu
