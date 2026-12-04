# E1 Natural Clean Seed 42 — Preflight Denetim Raporu

**Denetim kapsamı:** Yalnızca Natural Clean seed 42 veri artifact'leri, clean E1 runner ve dry-run güvenliği incelendi. Model eğitimi başlatılmadı; kod, deney sonuçları ve Rare-Class artifact'leri değiştirilmedi.

## 1. Veri bütünlüğü sonuçları

Natural seed 42 artifact'leri `results/clean_data_validation/natural_prior/seed_42/` altında mevcut. İstenen metinde geçen `natural/` klasörü mevcut değil; gerçek protokol klasör adı `natural_prior/`. Seed manifesti `protocol: natural_prior`, `seed: 42`, `status: completed` olarak kayıtlı.

Clean manifestteki örnekleme yapılandırması `configs/academic_natural.yaml`, SHA-256 `333181bb4c97d1891e3fefd2e8152a17ff772914707960c79a854403b02cf08f`. Bu dosya hash'i mevcut dosyayla eşleşti. E1 için kullanılmak istenen `configs/academic_natural_clean.yaml` SHA-256 değeri `582fc9092480553af1cfc9daa097953fb121189e8ca829f87b09a6836ebca1f3`; ayarları 600/1.000/5.000, multiclass, `natural_prior` olarak tanımlıyor.

NPZ'ler manifestten bağımsız olarak yüklendi. İç feature kimlikleri yeniden hesaplandı; örnek fingerprint'leri manifestle eşleşti. Clean loader'ın canonical kimlik doğrulaması ve duplicate kontrolü her splitte geçti; üç split çifti için içerik çakışması sıfır çıktı.

| Split | Boyut | Özellik sayısı | Artifact SHA-256 | Örnek fingerprint eşleşmesi |
|---|---:|---:|---|---|
| Train | 600 × 46 | 46 | `9e808e29bb72b94d4009fadea564fa73ae99dfe60b5c3aa4136d92d39ea4b214` | PASS |
| Validation | 1.000 × 46 | 46 | `930951a34e90f06981454bec7496d1f202a317dd5783a5e05cc4efbe0f7f6e3c` | PASS |
| Test | 5.000 × 46 | 46 | `daffd89d1380741e40051ce69182bd0722169e4c84a83ce02dc99c8c43c46e12` | PASS |

Mevcut train, validation ve test kaynak CSV'leri manifestte kayıtlı tam yollarda bulundu. Boyutları manifest kayıtlarıyla eşleşti ve kaynak dosyaların SHA-256 değerleri yeniden hesaplanarak manifestle doğrulandı.

| Kaynak split | Tam dosya yolu | Bayt | SHA-256 doğrulaması |
|---|---|---:|---|
| Train | `C:\Users\acer\OneDrive\Masaüstü\Proje\CICIOT23\train\train.csv` | 1,623,446,296 | PASS — `ede08dc57e57369fcf35a2b1ea81b81bad0a9a2ad91bc08eceb646bd89117b04` |
| Validation | `C:\Users\acer\OneDrive\Masaüstü\Proje\CICIOT23\validation\validation.csv` | 347,921,865 | PASS — `b13775e87ef64c8dd66c910d4585323f99b1209f2508c75a0a0a8d584caf20d8` |
| Test | `C:\Users\acer\OneDrive\Masaüstü\Proje\CICIOT23\test\test.csv` | 347,958,926 | PASS — `15aeb1f47a7bd3e3fc394d18d7b196b3640329abaae65d5220df4def6119bfc6` |

| Split çifti | İçerik çakışması |
|---|---:|
| Train–validation | 0 |
| Train–test | 0 |
| Validation–test | 0 |

Bu kontroller kayıt/hash düzeyindeki ayrıklığı doğrular; kalıcı olay kimliği olmadığı için farklı kayıtların fiziksel ağ olayları bakımından bağımsızlığını kanıtlamaz.

## 2. Sınıf destekleri

Dokuz grup sınıfı için seed 42 destekleri:

| Sınıf | Train | Validation | Test |
|---|---:|---:|---:|
| Benign | 14 | 23 | 118 |
| DDoS | 438 | 729 | 3.637 |
| DoS | 104 | 173 | 868 |
| Mirai | 34 | 56 | 284 |
| Recon | 4 | 8 | 37 |
| Spoofing | 6 | 11 | 52 |
| Web | 0 | 0 | 3 |
| BruteForce | 0 | 0 | 1 |
| Malware | 0 | 0 | 0 |
| **Toplam** | **600** | **1.000** | **5.000** |

Web, BruteForce ve Malware train/validation kümelerinde hiç bulunmadığı için model bu sınıflardan örnek görmez ve validation seçimi bu sınıflar hakkında sinyal taşımaz. Testte Web için üç, BruteForce için bir örnek vardır; bu destekler sınıf performansı hakkında güvenilir tahmin sağlamaz. Malware test desteği de sıfırdır; bu protokolde Malware recall/F1 ölçülemez. Rare-Class örneklerini eklemek veya sınıfları yapay olarak tamamlamak Natural protokolünü değiştirir; yapılmamalıdır.

## 3. Runner uyumluluğu

Mevcut runner Natural protokolünü desteklemiyor. Kodda birden fazla sabit Rare-Class kontrolü var:

- `src/clean_e1_runner.py:37, 95–108`: yalnızca `configs/academic_rare_class_clean.yaml` kabul ediliyor.
- `:126–127`: `clean_protocol` değerinin `rare_class` olması zorunlu.
- `:143–148`: artifact yolu ve manifest protokolü `rare_class` olarak sabit.
- `:200`: NPZ içindeki protokol `rare_class` olmalı.
- `:34–35, 244–246`: seed 42 test sınıf destekleri sabitlenmiş ve Malware=88 zorunlu.
- `:319–321, 376–393, 500, 534, 611`: run ID, rapor protokolü, komut önerisi, deney adları ve test Malware desteği Rare-Class olarak yazılıyor.

Natural artifact yolu da runner'ın kurduğu `clean_data_dir / rare_class / seed_42` yolundan farklıdır; gerçek yol `clean_data_dir / natural_prior / seed_42` biçimindedir. Bu nedenle manifest doğru Natural manifesti olarak mevcut olsa da runner onu seçemez.

Model listesi runner'da aynı 11 E1 modelini içeriyor ve `src/baselines.py:218–250` sabit klasik model yapılandırmalarını koruyor. Kod yapısı aynı modelleri çağırabilecek durumda; fakat Natural protokolüne ait başarılı bir dry-run veya eğitim olmadığı için 11 modelin Natural koşulundaki uçtan uca çalışma başarısı **NOT VERIFIED**. Eğitimde bulunmayan sınıflar, standart sınıflandırıcıların `classes_` kümesini gözlenen eğitim etiketleriyle sınırlar; testteki Web/BruteForce örnekleri bu sınıflara tahmin üretilememesi nedeniyle kaçırılabilir. Bu, veri örneklemini değiştirmeden raporlanması gereken protokol sonucudur.

## 4. Metrik hesaplama kontrolleri

Dokuz sınıfın sırası `CATEGORIES` ile sabitleniyor. Confusion matrix sabit 9 etiket üzerinden oluşturuluyor (`src/metrics.py:263–269`); sınıf başına metrik yardımcısı da sınıfları tek tek ele alıyor. Gerçek ve tahmin desteği birlikte sıfırsa precision/recall/F1 `None`, support `0` veriliyor (`src/metrics.py:230–249`). Böylece Natural testte Malware için ölçülemeyen metrikleri başarılı sıfır performansı gibi sunmamak mümkün.

Buna karşın genel Macro-F1 şu şekilde hesaplanıyor: `f1_score(y_true, y_pred, average="macro", zero_division=0)`; `labels=np.arange(9)` ile sabitlenmiyor (`src/metrics.py:225`). Validation sweep de aynı varsayılan etiket kümesini kullanıyor (`src/clean_e1_runner.py` içindeki validation sweep). scikit-learn bu durumda ortalamayı `y_true`/`y_pred` içinde görülen etiketler üzerinde alır. Natural validation'da bu altı sınıf vardır; Web, BruteForce ve Malware ortalama paydasına girmez. Testte Web ve BruteForce gerçek etiket olarak bulunur ancak çok az desteklidir; Malware hem gerçek hem tahmin etiketlerinde yoksa Macro-F1 paydasına girmez.

Sonuç olarak mevcut Macro-F1 hesabı aritmetik olarak geçerli olsa da “dokuz sınıfın tamamı için Macro-F1” değildir. Validation ile hiperparametre seçimi yalnızca örneklenmiş altı sınıfı değerlendirir. Bu davranış açıkça tanımlanmadan Natural E1 READY sayılamaz. Metrik politika belirlenirken sabit dokuz sınıf üzerinden `labels` verilmesi ve `zero_division` kuralının açıkça kaydedilmesi; ayrıca sıfır destekli test sınıflarının `not estimable` olarak raporlanması gerekir. Bu preflight sırasında metrik veya kod değiştirilmedi.

## 5. Cache ve çıktı güvenliği

Runner'ın clean yürütme yolu clean `.npz` dosyalarını açıkça okuyup preprocessing'i yeni run output'unda üretir; tarihî `sampled_splits.npz`, eski preprocessor, kernel veya checkpoint yükleyen bir çağrı bu akışta görünmüyor. `legacy_cache_used` manifest alanı da clean çalıştırmada `false` olarak yazılıyor. Ancak Natural yolu mevcut runner'da seçilemediğinden Natural için bu davranış CLI dry-run ile doğrulanamadı.

Önerilen `results/clean_revalidation/e1_natural_seed42/` dizini mevcut değil. Genel output doğrulayıcısı yalnızca `results/clean_revalidation/` altında yeni, var olmayan bir run dizinine izin veriyor (`src/clean_e1_runner.py:88–103`). Natural config ile gerçek CLI dry-run denendi; eğitim başlamadan `PreflightError` ile, çıkış kodu 2, durdu: “This pilot requires exactly configs/academic_rare_class_clean.yaml”. Komut output doğrulamasına ulaşmadan reddedildi; hiçbir output dizini oluşturulmadı. Rare-Class sonuç klasörleri bu incelemede değiştirilmedi.

## 6. Gerekli minimum düzeltmeler

Eğitimden önce en az şu kapsamlı uyarlamalar gereklidir; bu aşamada uygulanmadılar:

1. Runner'ın açıkça izin verilen Natural ve Rare-Class clean config'lerini kabul etmesi; protokolü config ve clean manifestten doğrulaması.
2. Artifact dizinini protokole göre `natural_prior/seed_42` ya da `rare_class/seed_42` olarak çözümlemesi; run ID, deney adı, dry-run özeti ve manifestte doğru protokolü kullanması.
3. Rare-Class test destekleri ve Malware=88 özel kontrolünü Natural'dan ayırması; Natural split desteklerini Natural manifestine karşı doğrulaması.
4. Validation Macro-F1 seçim metriğinin sınıf evrenini açıkça sabitlemesi veya destekli-sınıf metriğini ayrı bir adla raporlayıp sabit dokuz sınıf metriğini de vermesi. Testte destek 0 olan Malware için F1/recall “ölçülemez” olarak işaretlenmeli.
5. Natural config, manifest ve artifact'lere karşı çalışan; çıktı oluşturmayan; model fit/kernel/PCA/scaler fit yapmadığı test edilen Natural dry-run eklenmesi.

## 7. PASS / PARTIAL / FAIL değerlendirmesi

| Kontrol | Sonuç | Gerekçe |
|---|---|---|
| Natural seed-42 clean artifact'leri mevcut | PASS | Manifest ve 3 NPZ mevcut; doğru gerçek dizin `natural_prior/seed_42`. |
| Örnek boyutları ve özellik şeması | PASS | 600×46 / 1.000×46 / 5.000×46. |
| Kaynak CSV fingerprint doğrulaması | PASS | Üç kaynak dosyanın SHA-256 ve boyutları yeniden doğrulandı. |
| Örnek fingerprint ve split ayrıklığı | PASS | Manifestle eşleşti; üç split çakışması 0. |
| Split içi duplicate kontrolü | PASS | Clean split loader'ın canonical ID doğrulaması ve unique kontrolü geçti. |
| Doğal sınıf destekleri doğru manifestten alındı | PASS | Seed 42 grup destekleri yukarıda listelendi. |
| Aynı 11 modelin listede bulunması | PASS | Runner'ın model listesi Rare-Class E1 ile aynı. |
| Natural protokolünde model uçtan uca çalışabilirliği | PARTIAL | Kod modelleri çağırıyor, ancak Natural dry-run runner'ın sabit protokol kilidine takılıyor; model eğitimi yapılmadı. |
| Sıfır destekli sınıflar için Macro-F1 semantiği | FAIL | Seçim metriği sabit dokuz sınıfı kullanmıyor; Natural sonuçlarında payda belirsiz/altı gözlenen sınıfa bağlı. |
| Eski cache izolasyonu | PARTIAL | Clean path eski cache okumuyor; Natural'a özel runner dry-run'ı geçmediği için Natural yürütme zinciri teyit edilemedi. |
| Natural çıktı izolasyonu | PARTIAL | Hedef dizin yok ve genel guard güvenli; Natural dry-run output kontrol aşamasına ulaşmadı. |
| Dry-run sırasında eğitim başlamaması | PASS | Denenen dry-run protokol guard'ında reddedildi; `execute_run` çağrılmadı ve output oluşturulmadı. |

## 8. Karar

# NOT READY

Natural verinin kendisi seed 42 için bütünlük kontrollerinden geçti. Ancak mevcut clean E1 runner Rare-Class'e sabitlenmiştir ve Natural config'i/artifact'lerini kabul etmez. Buna ek olarak validation Macro-F1 sınıf kümesi sabit dokuz sınıfa göre hesaplanmıyor; Natural'da üç sınıfın validation desteği sıfır olduğu için model seçimi bu sınıfları değerlendirmiyor. Bu iki engel giderilip protokolü doğru okuyup sınıf desteğini açıkça raporlayan bir Natural dry-run başarıyla tamamlanmadan Natural E1 çalıştırılmamalıdır.

**Güvenli gerçek çalıştırma komutu:** doğrulanmış bir komut yoktur. Mevcut runner ile Natural `--dry-run` başarısız olduğundan hiçbir `--execute` komutu önerilmiyor. Deney başlatılmadı.

## 9. Kaynak dosyalar ve kanıt yolları

- Örnekler ve manifest: `results/clean_data_validation/natural_prior/seed_42/{train,validation,test}.npz`, `results/clean_data_validation/natural_prior/seed_42/manifest.json`.
- Toplu artifact validation: `results/clean_data_validation/artifact_validation.json`; sınıf destekleri: `results/clean_data_validation/class_supports.csv`.
- Veri protokol raporu: `CLEAN_DATA_PROTOCOL_REPORT.md`.
- E1 YAML: `configs/academic_natural_clean.yaml`; üretim YAML'ı manifestte `configs/academic_natural.yaml` olarak kayıtlı.
- Runner: `src/clean_e1_runner.py` (özellikle satır 34–37, 88–108, 126–148, 200–246, 315–395, 398 sonrası).
- Model/metric kodu: `src/baselines.py:187–290`; `src/metrics.py:225–269`; validation sweep `src/clean_e1_runner.py`.
- CLI: `scripts/run_clean_e1_pilot.py`; Natural dry-run çıktısı: `PreflightError`, exit code 2; output dizini oluşturulmadı.
