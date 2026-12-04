# E2 Clean Seed 2026 Final-State Provenance Readiness Report

**Kapsam:** Seed 123 Attempt02 arşivinin salt okunur kanıt denetimi, clean E2 sonuçlarına final-test-state provenance alanlarının eklenmesi ve Seed 2026 için readiness/dry-run. Bu çalışma sırasında hiçbir model eğitimi, SVC fit'i, kernel hesabı veya Nyström landmark üretimi yapılmadı.

**Karar:** Seed 123 eski koşusu için bağımsız final-test-state hash doğrulaması **NOT VERIFIABLE**; mevcut bağımsız kabul seviyesi **PARTIAL**. Yeni clean runner için provenance yazım düzeltmesi uygulandı. Seed 2026 preflight **READY (dry-run doğrulandı; eğitim yapılmadı)**.

## 1. Seed 123 Attempt02 kanıt değerlendirmesi

`results/clean_revalidation/e2_rare_seed123_attempt02/` salt okunur incelendi. Üst manifest `COMPLETED`; `fed_sample` ve `fed_class_noise` alt deney manifestleri de tamamlanmış. Her iki kolda validation seçimi round 5'i gösteriyor; kaydedilmiş `selected_validation_checkpoint.pkl` dosyalarının dosya SHA-256 değerleri üst manifestle eşleşiyor ve pickle içindeki state, `GlobalState.to_hash()` ile doğrulanıyor.

| Provenance kontrolü | fed_sample | fed_class_noise |
|---|---|---|
| Çalışma/aggregation tamamlanmış | PASS | PASS |
| Validation-selected round | 5 | 5 |
| Checkpoint dosyası SHA-256 | `83c441933b29ae9728d072f10a6bbeb01c42a10aab2e766c3d6dc582788124d8` | `315c7a47d5ca8b24cb57832aa205454a8b4aa95613e89b1c2c02d93af237d208` |
| Checkpoint'ten doğrulanan model-state hash | `737b6a77b3ac` | `213bb3755c24` |
| `selected_state_matches_final_test_state` kaydı | `true` | `true` |
| Final-test-state hash ayrı literal alanı | **Yok** | **Yok** |

`results.json` ve `run_manifest.json` seçilmiş checkpoint state hash'ini ve seçilen/test edilen state'lerin eşit olduğunu belirten boolean'ı içeriyor; fakat `final_test_model_state_hash` değerini ayrı saklamıyor. Boolean ve seçilmiş hash'ten eşitlik mantıksal olarak çıkarılabilir, ancak testte kullanılan gerçek state'in hash'i kalıcı bir alan olarak bulunmadığı ve test state'i eski artifact'lerden yeniden kurulup hash'lenemediği için talimattaki bağımsız doğrulama ölçütü bakımından bu değer **NOT VERIFIABLE** olarak işaretlendi. Seed 123 arşivine sonradan hash eklenmedi; mevcut `COMPLETED` durumu değiştirilmedi.

Önceki raporlama kayıtlarıyla yeniden kontrol edilen provenance: dataset fingerprint `123a94e7bc3bd13c32acf2a535fd64d2d557714cd4b2d4dbc77b4071dea544e8`; landmark hash `af6f27f920b5e9a3d836e866bf49d49b3fb46e63412f12ee022bf6b5173b69bf`; Nyström dönüşüm hash'i `8b520a3dddd56d219d45d884ddf5684fb30e74e496ba25ce88145da2c21c7ac6`. İki kolun aynı veri, partition, landmark/dönüşüm ve başlangıç provenance'ini kullandığı önceki run kayıtlarıyla uyumlu. Seed 123 koşusu tekrar çalıştırılmadı.

## 2. Hash kaydının nedeni ve gerçek kod akışı

`src/federation.py` içindeki `run_federated_experiment()` validation ile seçilen `global_state`'i final testten önce etkin state yapıyor; sonra `selected_validation_state_hash` ve `test_model_state_hash` alanlarını sonuç sözlüğüne ekliyor (clean runner checkpoint kaydetme yolunu açtığında). Mevcut state hash'i `GlobalState.to_hash()` tarafından model ağırlıklarının destek vektörleri, Nyström dönüşümü, katsayılar, bias ve sınıf sayısından türetilen SHA-256 özetinin **ilk 12 hexadecimal karakteri** olarak üretiliyor. Bu kısa model-state tanımlayıcısı, checkpoint dosyasının tam SHA-256 değeriyle aynı şey değildir.

Eksiklik federasyon katmanında hash'in hesaplanmaması değildi: iki değer çalışma sırasında mevcuttu ve clean runner eşitlik kontrolünü uyguluyordu. Eksiklik, `src/clean_e2_runner.py`'nin sonuç nesnesini kalıcılaştırırken seçilmiş state hash'ini ve boolean'ı kopyalayıp `test_model_state_hash` değerini sonuç/manifest şemasına taşımamasıydı.

## 3. Uygulanan minimum düzeltme

Clean E2 runner'a `resolve_final_test_state_provenance()` eklendi. Fonksiyon yalnızca gerçek federasyon sonucu sözlüğündeki iki state hash'i mevcut ve eşitse kabul ediyor; hash alanlarından biri boş/eksikse veya değerler farklıysa `PreflightError` ile fail-closed davranıyor. Yalnız `selected_state_matches_final_test_state=true` bulunması kabul edilmiyor.

Her aggregation kolunun kalıcı `results.json` kaydında ve üst `run_manifest.json` içindeki `selected_checkpoint_artifacts` kaydında şu alanlar ayrı tutulacak:

- `selected_model_state_hash`
- `final_test_model_state_hash`
- `selected_state_matches_final_test_state`

Ek olarak seçilmiş checkpoint payload'ındaki `global_state_hash`, federasyon sonucundaki seçilmiş state hash'iyle çapraz doğrulanıyor. Checkpoint dosya SHA-256'sı ayrı `selected_checkpoint_sha256` alanında kalıyor. Hash uyuşmazlığında normal başarı akışı tamamlanmıyor; üst run hata yakalama yolunda `FAILED` olarak kaydediliyor. Validation checkpoint seçimi, model eğitimi, test metrikleri veya deney hiperparametreleri değiştirilmedi.

## 4. Seed 2026 clean veri ve preprocessing doğrulaması

Seed 2026 config'i `configs/e2_clean_rare_seed2026_reference.yaml`; SHA-256: `8b7a835b4404ff98026d9c7350d62287d3b63de8dc5033d931d2cb7512979756`. Yeni config gerekmedi ve oluşturulmadı.

| Artifact | SHA-256 | Durum |
|---|---|---|
| Clean manifest | `ad842c3da5c30dff133cfca16321bae97227bf296c0ab43a22c723f3fd034778` | E1 seed 2026 manifestiyle eşleşti |
| Train NPZ | `b7c2f9682adc6830dfae001db9483c356febe9786fcf2c9a2a6f75047c8cfa62` | 600 × 46; eşleşti |
| Validation NPZ | `96857f8ad72c52712c7417116d727105b1a1622b95b4c98b54b1416f56602a2d` | 1,000 × 46; eşleşti |
| Test NPZ | `f4ec10c7929df5597e779505e1fe78d3393e2af7a7e1bae0fdbf122fb6d09046` | 5,000 × 46; eşleşti |
| Preprocessing artifact | `db9ce7b6f2cb06526cd952855a75e8ef986788c800f5bdda4cab63d63bb7136d` | E1 hash'iyle eşleşti; train-only fit provenance doğrulandı |

Manifestte kaynak CSV fingerprint'leri train `ede08dc57e57369fcf35a2b1ea81b81bad0a9a2ad91bc08eceb646bd89117b04`, validation `b13775e87ef64c8dd66c910d4585323f99b1209f2508c75a0a0a8d584caf20d8`, test `15aeb1f47a7bd3e3fc394d18d7b196b3640329abaae65d5220df4def6119bfc6` olarak kaydedilmiş. Dry-run, E1 kodlanmış örneklerine train/validation/test için bit düzeyinde eşitliği, finite değerleri ve split çiftleri arasında sıfır overlap'i bildirdi. Sınıf sırası dokuz sınıfın sabit sırasıyla uyumlu; test Malware desteği 88.

Seed 2026 partition'ı seed 2026 ile class-stratified IID kuralıyla kuruluyor. Dry-run'da üç istemci boyutu 204/200/196 ve partition hash'leri `aa073b9e34ffa5aacee26efe75c67884fe73321647f078548aa414d8641ba8b6`, `3e18fe2d818d74c437084d9798d77fc583e15075bf61a0f31207df17cef3cd64`, `a39f3669686b0bb32f86bce7f2e15f2ea893df844a404fd3d2e9666f0e70b658`. Kod testleri partition tekrarlanabilirliğini doğruluyor.

## 5. Seed 2026 protokol ve güvenlik preflight'ı

Seed 2026 için dry-run komutu başarıyla tamamlandı: `PREFLIGHT_VALIDATED_NOT_RUN`. Doğrulanan parametreler: 3 istemci, class-stratified IID, Nyström rank 16, kernel subsample 64, SGD, learning rate 0.20, 3 local epoch, en fazla 5 round, regularization 0.20, Crammer–Singer; `fed_sample` ve `fed_class_noise`; merkezi Nyström rank-16 SVC kontrolü. Bu değerler seed 42 Attempt02 referans protokolüyle uyumlu. Kernel noise ve DP gürültüsü kapalı; `locality` etiketi DP veya secure aggregation garantisi değildir.

Dry-run çıktı özeti:

- Legacy cache kullanımı: `false`.
- Kernel hesaplaması: yapılmadı.
- Preprocessing fit: yapılmadı; yalnız artifact provenance kontrol edildi.
- Nyström landmark üretimi: yapılmadı.
- Eğitim başladı: `false`.
- Beklenen output: `results/clean_revalidation/e2_rare_seed2026`.
- Output dry-run öncesinde ve sonrasında mevcut değil.
- Seed 123 attempt02 ve seed 42 attempt02 dosyaları bu işte değiştirilmedi.

Seed 2026 için doğrulanmış execute komutu:

```powershell
.\.venv-py310\Scripts\python.exe scripts/run_clean_e2_pilot.py --config configs/e2_clean_rare_seed2026_reference.yaml --seed 2026 --output results/clean_revalidation/e2_rare_seed2026 --execute
```

Bu komut yalnızca kullanıcı sonraki aşamada açıkça deney yürütme talimatı verirse kullanılmalıdır. Bu rapor komutu çalıştırmamıştır.

## 6. Test ve doğrulama sonuçları

| Kontrol | Sonuç |
|---|---:|
| Odaklı E2 runner + preprocessing identity testleri | **35 passed** |
| Tam `pytest tests -q` | **221 passed, 1 warning** (75.18 s; son çalıştırma) |
| Warning | scikit-learn, `y_pred` içinde `y_true`'da bulunmayan sınıf olduğu için uyarı verdi; test paketi başarılı |
| Hash alanı eksik/boş olduğunda ret | PASS |
| Eşit olmayan seçilmiş/test state hash'lerinde ret | PASS |
| Yalnız boolean true ile doğrulamayı geçememe | PASS |
| İki gerçek state hash'inin ayrı provenance alanlarına eşlenmesi | PASS (unit-level) |
| Checkpoint state hash'i ve kernel provenance kontrollerinin korunması | PASS |
| Seed 2026 dry-run | **PASS — PREFLIGHT_VALIDATED_NOT_RUN** |
| Seed 2026 output izolasyonu | PASS — dizin oluşturulmadı |

Yeni state alanlarının sonuç ve run manifest sözlüklerine bağlanması kod akışı ve unit testlerle doğrulandı. Gerçek execute entegrasyonu bu görevde eğitim yasağı nedeniyle çalıştırılmadı; dolayısıyla alanların gerçek model eğitimi sonrasında üretilmesi henüz bir eğitim koşusuyla gözlenmedi. Bu sınır, dry-run başarısından ayrı tutulmalıdır.

## 7. PASS / PARTIAL / FAIL değerlendirmesi

| Madde | Durum | Gerekçe |
|---|---|---|
| Seed 123 tamamlanmış run ve seçilmiş checkpoint kanıtı | PASS | Manifest, checkpoint SHA, state ve validation round doğrulandı |
| Seed 123 gerçek final-test-state hash'inin bağımsız doğrulanması | **PARTIAL / NOT VERIFIABLE** | Eski arşivde literal alan yok; eski dosyalara geriye dönük hash eklenmedi |
| Gelecekteki clean E2 için ayrı state hash alanları | PASS (kod/test) | İki hash ayrı kaydediliyor ve eşitlik zorunlu |
| Seed 2026 clean artifact/preprocessing ve dry-run | PASS | Manifest/hash/split/parametre/output kontrolleri geçti |
| Seed 2026 gerçek eğitim sonucu | NOT RUN | Bu görevde açıkça yasaklandı |

## 8. Kalan bilimsel ve uygulama sınırlamaları

Seed 123 yalnız bir rare-class clean seed'dir; seed 2026 çalıştırılmadı ve seed'ler aynı kaynak veri havuzundan örneklenir. Bu nedenle istatistiksel üstünlük çıkarımı yapılmaz. Model-state identifier mevcut `GlobalState.to_hash()` fonksiyonundaki 12 karakterlik SHA-256 önekidir; bu, tam uzunluklu kriptografik artifact fingerprint ile aynı güvenlik düzeyinde değildir. Checkpoint dosyası için tam SHA-256 ayrıca tutulur. E2 tek süreçli yazılım simülasyonudur; locality, DP veya secure aggregation sağlamaz. Merkezi SVC ve federatif SGD farklı optimizasyon hedefleri/çözücüleri kullanır. Dry-run, gerçek execute sırasında hash alanlarının yazılacağını kod/test düzeyinde doğrular, ancak model eğitimi yapmadığından canlı entegrasyon kanıtı üretmez.

**Seed 2026 kararı:** **READY (preflight/dry-run kapsamıyla).** Gerçek E2 eğitimi yapılmadı. Seed 123 eski koşusunun bağımsız kabulü, final test hash'inin literal kaydı bulunmadığı için **PARTIAL** kalır; bu tarihî koşunun manifesti `COMPLETED` olarak korunmuştur.
