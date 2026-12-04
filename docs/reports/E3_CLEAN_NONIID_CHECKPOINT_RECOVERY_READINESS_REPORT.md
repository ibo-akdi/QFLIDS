# E3 Clean Non-IID Checkpoint Recovery Readiness Report

**Karar: READY — yalnızca sonraki açıkça yetkilendirilmiş execute çağrıları için; bu görevde eğitim başlatılmadı.**  
**Tarih:** 2026-10-29

## 1. Özet

Seed 2026, alpha 0.1 başarısızlığında Python `os.replace(temp, selected_validation_checkpoint.pkl)` çağrısı Windows `PermissionError [WinError 5]` ile reddedildi. Kod aynı geçici dosya adını ve aynı seçili checkpoint hedefini her validation iyileşmesinde yeniden kullanıyordu. Başarısız artifact’lerde hedefte round 3, geçici dosyada round 4 bulunuyor; round 4’ün validation Macro-F1’i daha yüksekti. Dolayısıyla hata, validation iyileşmesi sırasında mevcut hedefi değiştirme işleminde meydana geldi.

Yazma handle’ı `with` bloğunda atomik taşıma öncesinde kapanıyor; geçici dosya ve hedef aynı klasörde, dolayısıyla aynı volume üzerinde. İki checkpoint’in ACL’leri mevcut kullanıcıya yazma izni veriyor ve dosyalar sonradan okunabiliyor. Ancak dosyanın o anda başka bir süreç tarafından kilitlenip kilitlenmediğine ilişkin kanıt yok. OneDrive, antivirüs, başka bir okuyucu veya anlık işletim sistemi davranışı **doğrulanmış kök neden değildir**. Hata kaynağının dış kilit/filtre sebebi `UNCONFIRMED` kalıyor.

Minimum önlem olarak clean E3 artık her validation round’ı için ayrı, değişmez checkpoint hedefi kullanıyor; geçici dosya benzersiz oluşturuluyor, flush/fsync sonrasında handle kapatılıyor ve yeni hedefe aynı klasörde rename ediliyor. Mevcut aggregation, optimizer, validation seçimi ve model state’i değişmedi. FAILED arşivi ve önceki sekiz başarılı koşu değiştirilmedi.

## 2. WinError 5 olayının kod yolu ve neden değerlendirmesi

`src/federation.py::persist_validation_checkpoint` önce `selected_validation_checkpoint.pkl.tmp` adıyla yazıyor, `pickle.dump`, `flush` ve `os.fsync` işlemlerini `with open(...)` içinde tamamlıyor, ardından `os.replace` ile sabit hedefi değiştiriyordu. Bu fonksiyon, `src/federation.py` içindeki validation Macro-F1 (eşitlikte Balanced Accuracy) iyileştiğinde çağrılıyordu. En iyi validation checkpoint’i birden çok round’da iyileşebildiği için aynı hedef tekrar tekrar güncellenebiliyordu. E3 runner’ı seçili checkpoint’i final testten önce yükleyip provenance ve model-state eşitliğini denetliyor.

Başarısız arşivde:

| Artifact | Boyut | SHA-256 | UTC değiştirilme zamanı | İçerik / kayıt |
|---|---:|---|---|---|
| `run_manifest.json` | 5,887 B | `9a83a8f579b14370ebd8c8738434e207f9db0baf1b0d861e7dc0c4a71fe722fd` | 2026-10-29 12:39:40.202587 | `FAILED`; WinError 5; config SHA `fa220505…246aa5` |
| `fed_sample/test_metrics.json` | 3,600 B | `3baae1c7e7958094021af2100c09b166fff0cc5aec007c1751df9f3b6fdc3a3b` | 12:39:33.957126 | Accuracy .1076, BA .249350, Macro-F1 .095677, Weighted-F1 .053692; bu yalnızca tamamlanan koldur |
| `fed_sample/experiment_manifest.json` | 4,548 B | `bb291b5891affcf94ed17d5a99a4e68058ca128ea587f72106b7a33a8dac7e1a` | 12:39:34.088222 | `fed_sample` artifact manifesti |
| `fed_class_noise/selected_validation_checkpoint.pkl` | 12,714 B | `b71a2071d560971431526a71ea453a97771758ecc037123476cc0f8bb999f5ec` | 12:39:40.136879 | Geçerli pickle, round 3, validation F1 .061006, state `94ff3d4a6095` |
| `fed_class_noise/selected_validation_checkpoint.pkl.tmp` | 13,832 B | `7a1f1e20f593dbae1faffe86b96d460cc7c3927f22d6a663b2ef716ef69b2feb` | 12:39:40.197291 | Geçerli pickle, round 4, validation F1 .088125, state `6d6ed4154f66` |
| `fed_class_noise/checkpoint_round_01.pkl` | 16,163 B | `51b1f300e4d3287274937337cea92f004103ee7ac18cbbba7bdd1d1766888ddb` | 12:39:40.043771 | Round checkpoint |
| `fed_class_noise/checkpoint_round_02.pkl` | 17,283 B | `886613738b8d2d48dde7a85b76e94e7a605a45da3077f36fd4b1aba8e2be083e` | 12:39:40.102509 | Round checkpoint |
| `fed_class_noise/checkpoint_round_03.pkl` | 18,401 B | `df76ba193d56eabf40174d1d433815aef7b1751fc031c058e35012f32f932d49` | 12:39:40.156445 | Round checkpoint |

Round 3 target ve round 4 `.tmp` ikisi de açılabilir pickle ve aynı dataset/config/partition/landmark/Nyström provenance değerlerini içeriyor. Round 4 `.tmp` dosyası başarısız atomic replacement’ın gerçekleşmediğini gösteriyor; bu dosyanın varlığı veya içeriği koşunun tamamlandığını kanıtlamaz. Round 5 için güvenilir son kayıt veya final test sonucu yoktur. FAILED dizini, `.tmp` dahil, **salt okunur bırakıldı**.

## 3. Uygulanan minimum düzeltme

Değiştirilen dosyalar:

- `src/federation.py`
  - `persist_validation_checkpoint` round formatı içeren path’leri destekliyor.
  - Her güncelleme için `tempfile.mkstemp` ile aynı klasörde benzersiz temp kullanılıyor.
  - Dosya `pickle.dump` sonrasında flush/fsync ediliyor ve rename öncesinde handle kapanıyor.
  - Round-specific immutable hedef varsa var olan hedefin üzerine yazma reddediliyor; yeni hedefe `os.rename` yapılıyor. Windows’ta hedef varsa `os.rename` fail-closed davranıyor.
  - Şablon kullanmayan eski çağıranlar için replace-in-place davranışı korunuyor; yalnızca geçici dosya adı artık benzersiz.
- `src/clean_e3_runner.py`
  - Her clean E3 aggregation kolu `selected_validation_checkpoint_round_{round:02d}.pkl` şablonunu kullanıyor ve validation ile seçilmiş round dosyasını doğruluyor.
  - Yalnızca `seed=2026, alpha=0.1` için `results/clean_revalidation/e3_rare_seed2026_alpha0.1_attempt02/` output’u allowlist’e eklendi.
  - Dry-run, checkpoint persistence politikasını raporluyor.
- `tests/test_clean_e3_runner.py`
  - Round’a göre birden fazla immutable checkpoint yazımı, mevcut round hedefinin reddi, simüle edilmiş PermissionError’da fail-closed davranış, attempt02 output allowlist’i ve eğitim başlatmayan dry-run testleri eklendi.

Model seçme kuralı değişmedi: validation fixed-9 Macro-F1, ardından validation Balanced Accuracy, ardından önceki/az round. Test metrikleri seçime girmiyor. Round başına checkpoint’ler üretilir; runner yalnızca seçilmiş round checkpoint’ini final testte kullanılan model state’iyle eşleştirip kayda alır.

## 4. Windows uyumluluk ve sınırlar

Yeni clean E3 yolu Windows üzerinde proje içindeki ayrılmış geçici test dizininde birden çok validation iyileşmesi olarak simüle edildi. Her round için benzersiz temp yazıldı, handle kapatıldı, aynı-volume `os.rename` başarılı oldu, checkpoint hash/pickle doğrulandı; mevcut immutable hedef tekrar yazılmaya çalışıldığında işlem reddedildi. Rename’e simüle edilmiş `PermissionError` verildiğinde hedef oluşmadı, temp temizlendi ve hata yukarı taşındı; başarıya çevrilmedi.

Bu, kullanılan Windows dosya sistemindeki normal yeni-hedef kayıt yolunu doğrular. Harici gerçek zamanlı kilit/antivirüs/OneDrive senaryosunun kaynağını belirlemez ve tüm dosya sistemlerinde rename garantisi iddiası değildir. Aynı cihazdaki başarılı test, başarısız olayın dış kilit nedenini ispatlamaz.

## 5. Bilimsel protokol ve provenance

Config değiştirilmedi: SHA-256 `fa220505034e86b8ddb160a13452672ddbc410814daad9c2de97acc304246aa5`. Seed 2026/alpha 0.1 dry-run ve failed manifestinde aynı config; partition fingerprint `0375aa9e11d6e9bc1a78a5a23789a4179f36b63342dc65a9a74ea2860c44108d`; preprocessing SHA-256 `db9ce7b6f2cb06526cd952855a75e8ef986788c800f5bdda4cab63d63bb7136d`. Model ve aggregation parametreleri aynıdır: 3 istemci, class-wise Dirichlet, rank 16, kernel subsample 64, 3 local epoch, en fazla 5 round, learning rate/regularization .20, SGD, Crammer–Singer, synthetic landmarks, `fed_sample` ve `fed_class_noise`.

Checkpoint payload ve final runner kontrolleri config, clean/E1 manifesti, dataset ve partition fingerprint’lerini; landmark ve Nyström fingerprint’lerini; selected round, validation metrikleri, checkpoint dosya SHA-256’sı ve seçilen/test edilen state hash eşitliğini denetlemeye devam ediyor. İki aggregation kolu yeni koşuda baştan çalıştırılacak; başarısız `fed_sample` kolundan state yükleme/resume yok.

## 6. FAILED arşivi ve önceki koşuların korunması

`results/clean_revalidation/e3_rare_seed2026_alpha0.1/` yalnızca envanter ve pickle okuması için açıldı; silme, taşıma, yeniden adlandırma veya yazma yapılmadı. Sekiz başarılı koşuya ve E1/E2, readiness, config, temiz veri veya makale dosyalarına yazılmadı. Yeni dry-run’lar yalnızca mevcut olmayan output yollarını doğruladı; deney output klasörleri oluşturulmadı.

## 7. Testler ve dry-run’lar

| Kontrol | Sonuç |
|---|---|
| Odaklı E3 runner/checkpoint testleri | **17 passed** (`tests/test_clean_e3_runner.py -q`, proje içi `--basetemp`) |
| Tam regresyon paketi | **238 passed, 1 warning** (`pytest tests -q` eşdeğeri); uyarı sklearn testinde `y_pred` içinde `y_true`’da bulunmayan sınıf olmasıyla ilgili |
| Attempt02, seed 2026 / alpha .1 | **PASS**; boyutlar 104/18/478; partition SHA `0375aa9e…`; JSD .135192; output yok; training/kernel/landmark yok; legacy cache yok |
| Seed 2026 / alpha .5 | **PASS**; boyutlar 58/119/423; partition SHA `b613dce1…`; JSD .066841 |
| Seed 2026 / alpha 1.0 | **PASS**; boyutlar 292/162/146; partition SHA `7747bf96…`; JSD .099292 |
| Seed 2026 / alpha 10.0 | **PASS**; boyutlar 311/154/135; partition SHA `7435182a…`; JSD .011842 |

Dört dry-run’da split overlap sıfır, preprocessing SHA aynı seed’in E1 clean artifact’iyle eşleşiyor, config SHA sabit, cache kullanılmıyor, output mevcut değil ve training başlamadı. Dört koşulun tamamında `kernel_or_landmarks_computed=false`; checkpoint-persistence ayarı etkin olarak bildirildi. Dry-run, gerçek checkpoint dosyası üretmedi.

Testlerin ilk çalıştırmasında pytest’in sandbox dışı geçici klasöründe Windows rename işlemi sandbox kısıtıyla engellendi; testler proje içindeki ayrı `--basetemp` altında tekrarlandı ve geçti. Tam regresyon da proje içindeki test-temp yolu ile geçti.

## 8. Readiness ve execute komutları

| Koşul | Output | Readiness |
|---|---|---|
| Seed 2026, alpha 0.1, Attempt02 | `results/clean_revalidation/e3_rare_seed2026_alpha0.1_attempt02/` | **READY** |
| Seed 2026, alpha 0.5 | `results/clean_revalidation/e3_rare_seed2026_alpha0.5/` | **READY** |
| Seed 2026, alpha 1.0 | `results/clean_revalidation/e3_rare_seed2026_alpha1/` | **READY** |
| Seed 2026, alpha 10.0 | `results/clean_revalidation/e3_rare_seed2026_alpha10/` | **READY** |

Aşağıdaki komutlar doğrulanmış execute komutlarıdır; **bu görevde çalıştırılmadılar**:

```powershell
.\.venv-py310\Scripts\python.exe scripts/run_clean_e3.py --config configs/e3_clean_noniid_reference.yaml --seed 2026 --alpha 0.1 --output results/clean_revalidation/e3_rare_seed2026_alpha0.1_attempt02 --execute
.\.venv-py310\Scripts\python.exe scripts/run_clean_e3.py --config configs/e3_clean_noniid_reference.yaml --seed 2026 --alpha 0.5 --output results/clean_revalidation/e3_rare_seed2026_alpha0.5 --execute
.\.venv-py310\Scripts\python.exe scripts/run_clean_e3.py --config configs/e3_clean_noniid_reference.yaml --seed 2026 --alpha 1.0 --output results/clean_revalidation/e3_rare_seed2026_alpha1 --execute
.\.venv-py310\Scripts\python.exe scripts/run_clean_e3.py --config configs/e3_clean_noniid_reference.yaml --seed 2026 --alpha 10.0 --output results/clean_revalidation/e3_rare_seed2026_alpha10 --execute
```

## 9. PASS / PARTIAL / FAIL

- **PASS:** Checkpoint kayıt yolu için değişmez round hedefleri ve benzersiz temp uygulandı; testlerde gerçek Windows dosya sistemi rename senaryosu geçti; 17 odaklı ve 238 regresyon testi başarılı; dört dry-run beklenen partition ve clean preprocessing’i doğruladı.
- **PARTIAL:** İlk WinError 5’in arkasındaki dış kilit/filtre süreci belirlenemedi. Bu nedenle OneDrive veya antivirüs kaynaklı kesin neden iddiası yoktur. Başarısız koşunun `fed_class_noise` final metrikleri yoktur.
- **FAIL:** Yeni düzeltme/test/dry-run sonucu olarak açık kalan hata yok. Tarihî başarısız koşu yine `FAILED` olarak korunur ve bu rapor onun tamamlanmış olduğu anlamına gelmez.

**Readiness:** Dört yeni koşu için **READY** (execute öncesinde output’un hâlâ bulunmadığı mevcut fail-closed preflight tarafından yeniden kontrol edilecek). Gerçek E3 eğitimi bu görevde başlatılmadı. E4–E9 başlatılmadı.

## 10. Bilimsel ve teknik sınırlamalar

Bu düzeltme model performansı hakkında yeni kanıt sağlamaz. Sonraki başarılı koşu dahi tek bir CICIoT2023 kaynak havuzu ve rare-class quota protokolüyle sınırlı olacaktır; farklı seed’ler bağımsız veri kümeleri değildir. `fed_class_noise`, cihaz gürültüsü veya fiziksel kuantum gürültüsü ölçümü değildir. `locality` formal Differential Privacy ya da secure aggregation sağlamaz. İletişim baytları gerçek ağ trafiği ölçümü değildir. Alpha değerleri gerçekleşen heterojenliğin tek başına ölçüsü değildir; JSD ve istemci boyutları birlikte yorumlanmalıdır.
