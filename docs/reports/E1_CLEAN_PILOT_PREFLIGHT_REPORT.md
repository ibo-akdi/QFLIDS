# QFL_IDS — E1 Clean Rare-Class Seed-42 Preflight Report

**Tarih:** 28 Ekim 2026  
**Amaç:** E1 temiz pilotunu çalıştırmadan önce veri, runner, preprocessing, cache ve çıktı güvenliğini doğrulamak.  
**Yapılmayanlar:** Model eğitimi, E1 pilotu, E2–E9, kod/YAML değişikliği veya tarihî sonuç değişikliği.

## 1. Yönetici kararı

**Nihai durum: NOT READY — pilot başlatılmamalı.** Rare-class clean seed-42 veri artifact'leri geçerli ve kaynak CSV fingerprint'leriyle uyumlu. Ancak mevcut E1 script'i temiz YAML'ı kullanmıyor; tarihî config, tarihî split cache'i ve tarihî çıktı klasörünü doğrudan sabitlemiş. Script çalıştırılırsa eski `sampled_splits.npz` dosyasını eğitim verisi olarak yükleyip eski E1 sonuç dizinine yazabilir. Bu, bu preflight'te aranan temel koruma koşullarını ihlal eder. Güvenli bir config-resolution/dry-run arayüzü de bulunmadığından doğrulanmış çalıştırma komutu verilemiyor.

Model eğitimi veya deney başlatılmadı. Bu rapor yalnızca mevcut runner'ın denetimi ve clean seed-42 artifact doğrulamasıdır.

## 2. Temiz veri ve fingerprint doğrulaması

Clean artifact kökü: `results/clean_data_validation/rare_class/seed_42/`.

| Split | Temiz artifact | Boyut | Kaynak CSV | Kaynak bytes | Kaynak SHA-256 | Artifact kontrolü |
|---|---|---:|---|---:|---|---|
| Train | `train.npz` | 600 × 46 | `CICIOT23/train/train.csv` | 1,623,446,296 | `ede08dc57e57369fcf35a2b1ea81b81bad0a9a2ad91bc08eceb646bd89117b04` | PASS |
| Validation | `validation.npz` | 1,000 × 46 | `CICIOT23/validation/validation.csv` | 347,921,865 | `b13775e87ef64c8dd66c910d4585323f99b1209f2508c75a0a0a8d584caf20d8` | PASS |
| Test | `test.npz` | 5,000 × 46 | `CICIOT23/test/test.csv` | 347,958,926 | `15aeb1f47a7bd3e3fc394d18d7b196b3640329abaae65d5220df4def6119bfc6` | PASS |

Üç kaynak dosya mevcut bulundu. Python 3.10 proje ortamında tam dosyalar yeniden SHA-256 ile tarandı; dosya boyutları ve hash'ler seed-42 clean manifestindeki değerlerle eşleşti. Manifestte yollar `src.config` tarafından çözülen `CICIOT23` train/validation/test yollarıdır (konsol Unicode gösterimi `Masaüstü` karakterlerini bozabiliyor; dosya varlığı, boyutu ve fingerprint eşleşmesi gerçek çözülmüş yollar üzerinden kontrol edildi).

`manifest.json` dosyasının kendisi mevcut; SHA-256: `974ea39c0640e9700eb15677a4fee2625258ff5231ee4fb7e5b47ef5c129db0f`. Manifest örnekleme protokolü `rare_class`, seed `42`, içerik kimliği algoritması `ciciot-canonical-feature-group-v1`, split önceliği test > validation > train olarak kaydediyor. Clean YAML SHA-256: `af34dbcd9dccb96478b71326e4ca469f08882d7ff999eadd0ae6175f5a710cb1`.

Her NPZ dosyası `load_clean_split` ile açıldı; satır kimlikleri ham 46 özellikten yeniden hesaplanıp artifact kimlikleriyle eşleşti. Bütün splitlerde satır sayısı, 46 özellik, sıralı şema ve split manifest metadata'sı doğrulandı.

### Sınıf destekleri

| Split (n) | Benign | DDoS | DoS | Mirai | Recon | Spoofing | Web | BruteForce | Malware |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train (600) | 10 | 356 | 64 | 30 | 50 | 20 | 50 | 10 | 10 |
| Validation (1,000) | 20 | 546 | 94 | 60 | 100 | 40 | 100 | 20 | 20 |
| Test (5,000) | 100 | 2,825 | 501 | 300 | 453 | 200 | 433 | 100 | 88 |

Malware test desteği istenen 100'ün altında; temiz kaynak havuzunda mevcut olan 88 kayıt kullanılmıştır. Bu destek açıkça raporlanmalı, 100'e tamamlanmış gibi gösterilmemelidir.

### Overlap ve içerik kontrolleri

Seed-42 üç split birlikte `validate_disjoint_splits` ile ham feature + label kontrolünden geçirildi:

- Train–validation: **0** içerik eşleşmesi
- Train–test: **0** içerik eşleşmesi
- Validation–test: **0** içerik eşleşmesi
- Split içi duplicate: **0** (her artifact'in kanonik feature ID'leri benzersiz)
- Aynı feature kimliğinde etiket çatışması: **0**

Bu, içerik-bazında ayrıklık kanıtıdır; kalıcı event/flow ID olmadığı için fiziksel ağ olayı düzeyinde bağımsızlığı kanıtlamaz.

## 3. Runner'ın gerçek veri kaynağı ve artifact/cache riski

İncelenen runner: `scripts/run_rare_class_e1_pilot.py`.

Runner'ın mevcut kodu şu seçimleri doğrudan yapıyor:

- `OUT=results/academic_e1_rare_class_seed42_20261019` sabit.
- `config_path=configs/academic_rare_class.yaml` sabit; clean YAML kullanılmıyor.
- `OUT/data/sampled_splits.npz` varsa doğrudan yükleniyor; dosyanın clean artifact kimliği/manifest'iyle karşılaştırılması yok.
- Cache yoksa legacy `build_quantum_dataset` çağrılıyor; bu durumda temiz config seçilmediğinden clean `rare_class/seed_42/{train,validation,test}.npz` yolu kullanılmıyor.
- `OUT` ve alt klasörler mevcut olduğunda `exist_ok=True` ile yeniden kullanılıyor.
- Split cache, scaler, train/validation/test kernel matrisleri ve sonuç CSV/JSON'ları doğrudan aynı tarihî OUT köküne yazılabiliyor.

Bu tarihî OUT klasörü mevcut ve içinde `data/sampled_splits.npz`, `data/preprocessor.pkl`, `kernels/K_train.npy`, `e1_manifest.json` ve geçmiş E1 sonuçları bulunuyor. Dolayısıyla script'in ilk davranışı temiz artifact'leri yüklemek değil, eski split cache'ini yüklemek; sonraki davranışı da eski çıktıları üzerine yazabilmektir. Cache doğrulama imzası clean protocol, artifact manifesti veya clean split hashlerine bağlı değildir.

Ek riskler:

- E1 script'i doğrudan kernel matrisini bu OUT altında kaydeder; mevcut dosyalarla kernel reuse/overwrite ihtimali vardır.
- E1 script'i PCA transform edilmiş veriyi de `sampled_splits.npz` içinde cache'ler; cache varsa scaler/PCA yeniden fit edilmez.
- E1'de Nyström yok; landmark/checkpoint reuse bu runner'da uygulanmıyor. Bu, split cache ve kernel cache riskini ortadan kaldırmıyor.
- Hiçbir E1 `--config`, `--seed`, `--output`, `--no-cache` veya dry-run seçeneği tanımlı değil. Script import/execute olduğunda eğitim akışını başlatır.
- İstenen yeni çıktı `results/clean_revalidation/e1_rare_seed42/` şu anda mevcut değil; bu olumlu, fakat mevcut script bu yolu seçemiyor.

**Sonuç:** Eski artifact karışma riski doğrulandı. Bu başlıkta PASS verilemez.

## 4. E1 model ve değerlendirme akışı

Runner'ın amaçladığı 11 ana model:

1. Ham özellikli Logistic Regression
2. Ham özellikli RBF-SVM
3. Ham özellikli Random Forest
4. Ham özellikli LightGBM
5. Ham özellikli XGBoost
6. PCA4 Logistic Regression
7. PCA4 RBF-SVM
8. PCA4 Random Forest
9. PCA4 LightGBM
10. PCA4 XGBoost
11. Merkezi sabit dört-kübit QKSVM

Script ayrıca PCA4 RBF-SVM ve QKSVM için C/class-weight validation sweep'i ve validation-selected ek değerlendirme kaydı oluşturuyor. Sınıf raporları sabit dokuz sınıf sırasını kullanıyor; test Malware desteği 88 olmalı.

### Doğrulanan metodoloji ve sınırlar

- `src/data_pipeline.py` clean branch'i kullanıldığında `GlobalPreprocessor.fit(X_train)` uygular; validation/test yalnızca transform edilir. Ancak mevcut E1 script'i clean config'i yüklemediği ve eski `sampled_splits.npz` cache'ini öncelikli okuduğu için bu doğru kod yolu mevcut komutla garanti edilmiyor.
- Script'in QKSVM ve PCA4 RBF kernel hiperparametre grid'i validation Macro-F1 ile seçiliyor; test kernel'i seçim dondurulduktan sonra hesaplanıyor. Bu sıra kaynak kodda doğru kurulmuş.
- Klasik ham/PCA4 baseline'lar sabit parametrelerle `run_classical_baselines(Xtr, ytr, Xte, yte, ...)` çağrılıyor; bu fonksiyon train'de fit edip test metriğini hesaplıyor. Kodda bu klasik kollar için validation tabanlı hiperparametre seçimi yapılmıyor; test etiketinin grid seçimine girmesi görünmüyor. Makalede sabit baseline ayarları ve QKSVM/RBF validation sweep ayrımı doğru anlatılmalı.
- Klasik ve QKSVM modelleri aynı yüklü `Xtr/ytr/Xte/yte` dizileri kullanacak şekilde yazılmış; fakat mevcut diziler tarihî cache'ten gelebileceği için bu durum clean artifact eşitliğini kanıtlamıyor.
- PCA4, train-only pipeline içinde fit edilir. Ancak geçerli clean run için mevcut legacy cache kullanılmamalı ve yeni run manifesti `preprocessing_fit_split=train_only` kaydını doğrudan clean loader çıktısına bağlamalıdır.
- QKSVM'de landmark/Nyström yok; tam train Gram matrisi kullanılıyor. Test örnekleri fit/kernel eğitim referansı olarak kullanılmıyor, fakat mevcut stale cache riski nedeniyle clean split provenance garanti edilmiyor.
- Metric helper genel Macro-F1'i `average="macro", zero_division=0` ile hesaplıyor; sınıf adları `CATEGORIES` sabit sırasından geliyor. Rare seed-42 validation/testte bütün dokuz sınıfın desteği var; sonuç manifestinde support ve etiket sırası yine saklanmalı.

### Tarihî E1 ile clean pilot arasındaki önemli farklar

| Unsur | Tarihî E1 rare runner | İstenen clean pilot |
|---|---|---|
| YAML | `configs/academic_rare_class.yaml` | `configs/academic_rare_class_clean.yaml` |
| Veri kaynağı | Öncelikle tarihî `sampled_splits.npz`; cache yoksa legacy CSV sampling | `results/clean_data_validation/rare_class/seed_42/*.npz` strict loader |
| Split identity | Tarihî sample hashleri; seed-42 arşivinde val overlap kaydı vardı | Clean artifact feature IDs ve sıfır overlap |
| Test Malware support | Tarihî manifestte 89 | Temiz artifact'te 88 |
| Sonuç dizini | Mevcut `results/academic_e1_rare_class_seed42_20261019/` | Yeni `results/clean_revalidation/e1_rare_seed42/` |
| Cache yaklaşımı | Var olan cache otomatik yükleniyor | Clean artifact manifest/sample hashes ile doğrulanmış, yeni cache/output |
| Modeller ve sabit parametreler | 11 ana model; QKSVM/PCA4 RBF için validation grid | Aynı E1 kapsamı isteniyor; ayar değişiklikleri kayda geçirilmeli |

## 5. Konfigürasyon ve çıktı izolasyonu

Clean config veri boyutlarını ve clean protocol'u doğru tanımlıyor: 600/1.000/5.000, `task=multiclass`, PCA bileşen sayısı 4, `clean_protocol=rare_class`, artifact root `results/clean_data_validation`. Temiz artifact seçiminde YAML'daki seed listesine değil, açıkça seed 42'ye karşılık gelen dizine gidilmesi gerekir.

Ancak E1 runner bu YAML'a bağlanmıyor ve çıktı yolunu parametre olarak almıyor. Clean YAML içinde federatif ayarlar da mevcut (ör. 2 round, 8 landmark, `fed_class_noise`); E1 bunları kullanmamalı ve E2 ayarlarıyla karıştırmamalıdır. Clean E1'de E2 federatif parametrelerinin değiştirilmesi gerekmiyor.

Yeni output klasörü henüz yok; bu yüzden hedefin kendisi çakışmasız. Fakat runner hedefi seçemediği için çıktı izolasyonu **FAIL**. Geçerli çözüm, daha sonraki ayrı uygulama aşamasında runner'ın açık config/seed/output argümanları alması veya clean E1 için ayrı bir runner üretip mevcut eski script'e dokunmadan yeni ve boş output köküne yazmasıdır. O değişiklikler bu preflight kapsamında yapılmadı.

## 6. Çalıştırma komutu

Mevcut runner için güvenli, doğrulanmış bir komut **yoktur**. Aşağıdaki eski komut çalıştırılmamalıdır; legacy YAML'ı seçer, eski cache'i okur ve tarihî sonuç klasörüne yazabilir:

```powershell
.\.venv-py310\Scripts\python.exe scripts/run_rare_class_e1_pilot.py
```

İstenen config/output seçenekleri bu runner'da tanımlı olmadığından aşağıdaki biçim de şu an geçerli/doğrulanmış komut değildir; yalnızca gelecekte runner arayüzü eklendiğinde hedeflenen çağrı sözleşmesini gösterir:

```text
<Python 3.10> <clean-E1-runner> --config configs/academic_rare_class_clean.yaml --seed 42 --output results/clean_revalidation/e1_rare_seed42 --disable-cache
```

Bu rapor hiçbir komutu uygulamadı. Güvenli dry-run/config-resolution seçeneği bulunmadı; doğrudan runner çalıştırmak model eğitimini başlatacağından denenmedi.

## 7. PASS / PARTIAL / FAIL değerlendirmesi

| Kontrol | Durum | Kanıt / açıklama |
|---|---|---|
| Clean train/validation/test artifact mevcut ve 600/1000/5000 | **PASS** | Üç NPZ yüklendi; boyut ve 46 özellik şeması doğru. |
| Kaynak CSV mevcut, boyut ve SHA-256 manifestle eşleşiyor | **PASS** | Üç kaynak CSV yeniden tarandı; tüm fingerprint'ler eşleşti. |
| Manifest/protokol/seed ve sample identity doğrulaması | **PASS** | Seed-42 manifesti; NPZ canonical feature IDs ham özelliklerden yeniden hesaplanarak doğrulandı. |
| Splitler arası overlap yok | **PASS** | Train–val, train–test, val–test sıfır. |
| Split içi duplicate ve label conflict yok | **PASS** | Her splitte ID benzersiz; splitler arası aynı ID'de etiket çatışması yok. |
| Sınıf desteği ve düşük Malware desteği raporlandı | **PASS** | Test Malware=88, train BruteForce/Malware=10'ar. |
| E1 runner clean YAML/artifact'lerini gerçekten çözüyor | **FAIL** | Runner legacy YAML'a sabit ve tarihî sampled cache'i önce yüklüyor. |
| Eski split/PCA/kernel cache kullanılma riski yok | **FAIL** | Tarihî OUT ve cache'ler mevcut, doğrulama olmadan yükleniyor. |
| E1 yeni, ayrı output path'ine yazıyor | **FAIL** | Runner OUT eski E1 klasörüne sabit; klasör zaten mevcut. |
| Train-only scaler/PCA clean run'da garanti | **PARTIAL** | Clean loader yolu train-only fit yapıyor; mevcut runner cache-hit ile bu yolu atlayabilir. |
| Validation/test model seçimi disiplini | **PARTIAL** | QKSVM/PCA4 RBF grid'i val'de; klasik baseline parametreleri sabit. Fakat stale cache clean provenance'i bozar. |
| Güvenli dry-run/config-resolution mevcut | **FAIL** | Runner'da argüman veya dry-run yok; çalıştırma eğitim başlatır. |
| Güvenli ve doğrulanmış E1 çalıştırma komutu | **FAIL** | Runner config ve output override desteklemiyor. |

## 8. Gerekli minimum düzeltmeler ve nihai öneri

Pilot başlamadan önce, mevcut eski E1 kodunu/sonuçlarını koruyarak şu minimum runner düzeltmesi veya ayrı clean runner gereklidir:

1. Config, seed ve output yolunu açık argümanlardan almak; varsayılan olarak clean E1'de legacy config/cache kullanmamak.
2. `clean_protocol=rare_class` artifact'lerini yüklemek; manifestteki seed, sample hashleri, destekleri ve source fingerprint'lerini koşu manifestine kopyalayıp yeniden doğrulamak.
3. Eski `sampled_splits.npz`, scaler, kernel veya model checkpoint'lerini sessizce yüklememek; clean run için yeni output/cache kökü kullanmak.
4. Çıktı dizini mevcutsa abort etmek; yeni `results/clean_revalidation/e1_rare_seed42/` köküne yazmak.
5. Modeller arası train/test row hash eşitliğini assert etmek; PCA'nın clean train splitinde fit edildiğini ve validation/test'in yalnız transform edildiğini kaydetmek.
6. QKSVM/RBF validation sweep'ini validation Macro-F1 ile seçip test değerlendirmesini seçim dondurulduktan sonra bir kez yapmak; sabit klasik baseline ayarlarını manifestte belirtmek.
7. Clean E1 manifestinde E1 model listesini, sabit/validation-selected sonuç ayrımını, class ordering/zero-division kuralını, clean data/config/implementation hashes ve run completion status'u kaydetmek.

**Öneri:** Mevcut runner ile E1 clean pilotu başlatmayın. Yukarıdaki minimum izolasyon düzeltmeleri ayrı onaylı uygulama aşamasında tamamlanıp yalnızca config-resolution/dry-run veya non-training preflight ile doğrulandıktan sonra seed-42 rare-class E1 başlatılabilir. Bu karar E2–E9'u başlatma izni değildir.

## Kanıt dosyaları

- `CLEAN_DATA_PROTOCOL_REPORT.md`
- `CLEAN_EXPERIMENT_REVALIDATION_PLAN.md`
- `configs/academic_rare_class_clean.yaml`
- `results/clean_data_validation/rare_class/seed_42/{manifest.json,train.npz,validation.npz,test.npz}`
- `results/clean_data_validation/artifact_validation.json`
- `results/clean_data_validation/class_supports.csv`
- `scripts/run_rare_class_e1_pilot.py`
- `src/data_pipeline.py` (`build_quantum_dataset`, clean artifact branch, train-only preprocessor fit)
- `src/clean_data_protocol.py` (`load_clean_split`, `validate_disjoint_splits`)
- `src/baselines.py`, `src/metrics.py`, `src/quantum_kernel.py`
- Tarihî risk doğrulaması: `results/academic_e1_rare_class_seed42_20261019/`
