# E2 Clean Federated Preflight Report

**Karar: NOT READY.** Bu inceleme yalnızca dosya, manifest ve kod akışı denetimidir. Model eğitimi, kernel hesabı veya deney koşusu başlatılmadı; kod, tarihî sonuçlar ve makale değiştirilmedi.

## 1. E2 tarihî metodolojisi

E2 dosyaları tek bir sabit protokolü değil, birbirini izleyen pilot ve optimizasyon aşamalarını kaydediyor. Bu nedenle aşağıdaki yapılandırmalar birbirine karıştırılmamalıdır.

| Aşama | Veri / seed | İstemci ve partition | Model / optimizer | Toplulaştırma ve değerlendirme | Kaynak |
|---|---|---|---|---|---|
| İlk E2 rare-class pilotu | Eski örneklenmiş 600/1.000/5.000; seed 42 | 3 istemci; tümü her round; `iid_partition_indices` ile sınıf tabakalı IID; config’teki `alpha=0.5` bu akışta Dirichlet bölmesi üretmiyor | 4-qubit girdili sabit fidelity kernel; Nyström rank 8; istemci başına kernel subsample 8; `C=5`; SGD, 1 local epoch, LR 0.1, regularization 0.2 ve Crammer–Singer yapılandırma varsayılanları | `fed_class_noise`; privacy mode `locality`; 2 round. Validation round metrikleri raporlanıyor; çağrı `select_best_validation_checkpoint=True` geçmiyor. Test, son model değerlendirmesi ve yerel QKSVM karşılaştırmaları için kullanılıyor. | `scripts/run_rare_class_e2_pilot.py`; `results/academic_e2_rare_class_seed42_20261019/e2_preflight_manifest.json`; `.../E2/federated/experiment_manifest.json`; `src/config.py`; `src/experiments.py` |
| Alt örnekleme / rank teşhisi | Eski seed-42 E2 bölümleri | Aynı istemci satırları; IID | Rank 8 ve 16; subsample 64; LR 0.1; regularization 0.2; 2 ve 5 round kontrolü | `fed_class_noise`; checkpoint validation Macro-F1 ile, eşitlikte BA ve daha az round ile seçilmiş | `results/e2_subsample_fix_seed42_20261020/manifest.json`, `report.md` |
| Üç seed’li E2 aggregation karşılaştırması | Eski E1 rare seed 42/123/2026 arşiv örnekleri | 3 istemci; aynı koşul içinde yöntemler aynı IID istemci bölümlerini kullanmış | Rank 16; subsample 64; LR 0.20; 3 local epoch; en fazla 5 round; regularization 0.2; Crammer–Singer | `fed_sample` ile `fed_class_noise`; checkpoint yalnızca validation Macro-F1’den, test seçimden sonra tek kez. Merkezi Nyström rank-16 SVC kontrolü mevcut. | `results/e2_multiseed_aggregation_seed42_123_2026_20261020/manifest.json`, `report.md`, seed `metrics.json` dosyaları |

İlk pilotun manifestinde `rank=8`, `kernel_subsample=8`, `rounds=2`, `aggregation=fed_class_noise`, `privacy_mode=locality`, 3/3 istemci katılımı ve sentetik seed-42 landmark’ları açıkça kayıtlıdır. E2 modelindeki güncel çekirdek optimizasyonunun gerçek varsayılanları `src/config.py` içindeki `optimizer='sgd'`, `local_epochs=1`, `learning_rate=0.1`, `regularization=0.2`, `multiclass_strategy='crammer_singer'` alanlarından gelir. İlk manifestin bunların hepsini tek tek etkin ayar olarak yazmaması kayıt eksikliğidir; varsayılan kod değerlerine dayanan çıkarım olarak değerlendirilmelidir.

Sonraki üç seed’li aggregation deneyi farklı bir E2 protokolüdür: rank 16 ve subsample 64, 5’e kadar round, LR 0.20/3 epoch; hem saf örnek-ağırlıklı FedAvg (`fed_sample`) hem `fed_class_noise` çalıştırılmıştır. Çıktı manifesti seed 42 için eski E1/E2 split hash’lerini kullanır; clean Rare seed 42 ile aynı veri bölümü değildir.

## 2. Clean YAML ile tarihî parametre karşılaştırması

`configs/academic_rare_class_clean.yaml` şu değerleri tanımlar: Rare-Class clean, seed listesi 42/123/2026, 600/1.000/5.000 örnek, 3 istemci, 2 round, `partition_type=iid`, `dirichlet_alpha=0.5`, `aggregation=fed_class_noise`, rank 8, sentetik landmark, subsample 64, `C=5`, 4 kübit ve gürültüsüz kernel. Federated optimizer alanları YAML’de bulunmadığından `src/config.py` varsayılanları (SGD/1 epoch/LR 0.1/regularization 0.2/Crammer–Singer) devreye girer.

Bu YAML ilk E2 pilotunun çoğu parametresini koruyor; tek açık parametre farkı, sınıf-kapsayıcı örnekleme düzeltmesinden sonra `kernel_subsample` değerinin 8’den 64’e çıkarılmış olmasıdır. Buna karşılık, E2’nin daha sonraki üç seed’li optimizer/aggregation referansına göre YAML hâlâ rank 8 (16 değil), 2 round (en çok 5 değil), LR 0.1 (0.20 değil) ve 1 local epoch (3 değil) kullanır; ayrıca yalnızca `fed_class_noise` içerir. Bu nedenle clean YAML tek başına hangi E2 bilimsel protokolünün yeniden doğrulanacağını belirlemiyor. Parametreleri sessizce değiştirmek veya farklı E2 aşamalarını aynı sonuç tablosunda birleştirmek uygun olmaz.

| Parametre | İlk tarihî pilot | Clean YAML | Sonraki E2 üç-seed protokolü |
|---|---:|---:|---:|
| Train/validation/test | 600/1.000/5.000 | 600/1.000/5.000 | 600/1.000/5.000 |
| İstemci / katılım | 3 / tümü | 3 / tümü | 3 / tümü |
| Partition | Sınıf-tabakalı IID | IID; alpha alanı belirtilmiş | Eşleştirilmiş IID bölümü |
| Nyström rank | 8 | 8 | 16 |
| Kernel subsample | 8 | 64 | 64 |
| Round | 2 | 2 | 1–5; validation seçimi |
| LR / local epoch / regularization | 0.1 / 1 / 0.2 (kod varsayılanları) | 0.1 / 1 / 0.2 (kod varsayılanları) | 0.20 / 3 / 0.2 |
| Aggregation | `fed_class_noise` | `fed_class_noise` | `fed_sample` ve `fed_class_noise` |
| Landmark kaynağı | Sentetik, seed 42 | Sentetik | Sentetik, her seed için hash kayıtlı |

## 3. Clean veri bütünlüğü ve E1 ile eşleşme

Clean Rare-Class seed 42 dosyaları mevcut ve boyutları beklenen şekildedir: `train.npz` 600×46, `validation.npz` 1.000×46, `test.npz` 5.000×46. Her split içindeki kanonik feature ID’leri tekildir; E1 clean manifestinde üç split çifti için overlap 0 kayıtlıdır. E1 clean run manifesti de 0 overlap, 600/1.000/5.000 boyutlarını ve test Malware desteği 88’i bildirir.

| Split | Clean NPZ SHA-256 | E1 clean run manifest SHA-256 | E1 clean ile eşit mi? |
|---|---|---|---|
| Train | `3b6adc3338258001fb06beb9bfbae319d4cc04097de3b711a0b4977dcfe6bacb` | `3b6adc3338258001fb06beb9bfbae319d4cc04097de3b711a0b4977dcfe6bacb` | Evet |
| Validation | `d1518519627f0ed22aad28ce6b5204510ef0184b718bf89e212fc4ea49d18f44` | `d1518519627f0ed22aad28ce6b5204510ef0184b718bf89e212fc4ea49d18f44` | Evet |
| Test | `3c3b39575b187d05f4c3249c6898d3c0565f3062651091f50fda45739545db92` | `3c3b39575b187d05f4c3249c6898d3c0565f3062651091f50fda45739545db92` | Evet |

Clean manifest SHA-256: `974ea39c0640e9700eb15677a4fee2625258ff5231ee4fb7e5b47ef5c129db0f`; E1 clean run manifestinde referans verilen değerle eşleşir. E1 run manifestindeki train/validation/test kaynak CSV hash’leri de clean sampling manifestindeki kaydedilmiş hash’lerle eşleşir. Bu preflight’ta büyük kaynak CSV’ler yeniden taranmadı; kaynak hash kanıtı mevcut clean ve E1 manifest kayıtlarına dayanır.

Clean E1’de kullanılan sabit sınıf sırası: Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware. Clean E1 ve önerilen E2 için artifact’ler aynı olduğu için ham örnek/etiket bölümleri eşleşebilir. Ancak eski E2 örnekleri clean E1 ile eşleşmez: tarihî E2 preflight’ında test Malware desteği 89 iken clean seed 42’de 88’dir; tarihî E2 split hash’leri de farklı örnekleme zincirine aittir. Eski E2 sonuçları clean E1 ile doğrudan karşılaştırılmamalıdır.

Clean loader (`src/data_pipeline.py`, `build_quantum_dataset`) `clean_protocol` varsa doğrudan clean NPZ dosyalarını açar, boyut/schema/feature identity ve split ayrıklığını doğrular, etiketleri sabit taksonomiye kodlar. `GlobalPreprocessor` yalnızca train üzerinde fit edilir; validation/test yalnızca transform edilir. Temiz olmayan akışta CSV örnekleyicisi kullanılır. E2’nin tarihî script’i açıkça `configs/academic_rare_class.yaml` yükleyip `build_quantum_dataset` çağırdığı için clean YAML/NPZ’yi kullanmıyor.

İstemci partition’ı tarihî E2’de `iid_partition_indices` ile her sınıfı istemcilere böler; tüm train satırları bir defa ve aynı indekslerle kuantum/raw-feature klasik istemcilerine verilir. Clean E2’de aynı indeks listesinin hem encoded hem raw görünüm için tekrar kullanılacağı doğrulanmalıdır. Bu kontrol eski pilotta bulunur; ancak yeni clean E2 run’ı için henüz gerçekleşmiş değildir.

## 4. E1–E2 karşılaştırmasının güvenilirliği

- **Aynı temiz örnekler:** E1 clean artifact’leri E2 clean için kullanılmaya aday aynı dosyalardır. E1 ve E2 aynı clean dizini yükleyecek şekilde güvenli bir E2 runner henüz yoktur. Tarihî E2 bu dosyaları kullanmadı.
- **Etiket ve metrikler:** `encode_labels` aynı dokuz kategorili `CATEGORIES` sırasını kullanır. E1 clean ana Macro-F1’i sabit 9 etiket ve `zero_division=0` ile hesaplar. E2 federatif confusion-matrix yolu dokuz sınıflı matristen Macro-F1 üretir; rare clean testte dokuz sınıfın tümü pozitif desteğe sahip olduğundan bu tanım uyumlu hale getirilebilir. E2 local `evaluate_predictions` çağrısının Macro-F1 etiketi varsayılan olarak gözlenen `y_true/y_pred` birleşimidir; clean run raporunda E1 ile aynı fixed-9 tanımını sağlayıp sağlamadığı açıkça kayıt altına alınmalıdır.
- **Kernel farkı:** E1 merkezi QKSVM tam eğitim Gram matrisi üzerinde precomputed-kernel SVC’dir. Federatif QKSVM sentetik landmark’lardan oluşturulan Nyström özelliklerini kullanır ve bu uzayda istemci tarafı SGD ile doğrusal çok sınıflı SVM güncellemeleri üretir. İlk E2’de merkezi referans E1 tam-kernel QKSVM idi; merkezi Nyström SVC kontrolü yoktu. Sonraki E2 teşhislerinde merkezi Nyström SVC kontrolü vardır, fakat bunlar eski (temizlenmemiş) örneklerle çalışmıştır.
- **Ayrıştırma:** Tam-kernel merkezi SVC ile federatif Nyström doğrusal-SVM karşılaştırmasındaki fark yalnızca federasyona atfedilemez. Kernel yaklaşım hatası/rank, lokal optimizasyon hedefi, round bütçesi ve toplulaştırma farkları iç içedir. Clean pilotta bu etkileri ayırmak için aynı temiz train-only dönüşüm ve landmark’larla merkezi Nyström SVC kontrolü gerekir; bu henüz clean koşuda kanıtlanmamıştır.
- **Kernel parametreleri:** Clean YAML `n_qubits=4`, `n_layers=2`, `kernel_type=iqp_zzfm` beyan eder. E2 akışında `run_e2_local_vs_federated` `run_federated_experiment` çağrısına qubit sayısı dışında kernel type/layer parametresi geçirmez; `compute_kernel_matrix` varsayılan sabit feature-state/fidelity kernel yolunu kullanır. `src/quantum_kernel.py` fonksiyonları da `kernel_type` veya `n_layers` parametresi almaz. E1 clean manifesti de historical E1 runner’ın bu iki YAML alanını kernel fonksiyonuna aktarmadığını kaydeder. Raporlanacak gerçek kernel, kodun sabit 4-qubit haritasıdır; YAML alanlarının etkin parametre olduğu iddia edilmemelidir.
- **Validation/test:** Preprocessing fit’i train-only’dir. E2 federasyon kodunda validation her round sonunda yerel shard’larda değerlendirilip yalnızca confusion/loss özetleri birleştirilir; test değerlendirmesi turlar bittiğinde yapılır. İlk E2 wrapper’ı `select_best_validation_checkpoint` parametresini açmadığından sabit round sayısıyla çalışır. Üç-seed E2 script’i ise validation Macro-F1 ile round seçip test değerlendirmesini seçim sonrasında yapar. Bu protokoller ayrıdır ve clean koşu için hangisinin uygulanacağı manifestte belirlenmelidir. Kod aynı süreçte tüm split dizilerine erişebilir; bu, gerçek istemci süreç izolasyonu değildir.

## 5. Federatif veri yerelliği

E2 bir tek-süreç yazılım simülasyonudur. Train özellikleri merkezi olarak preprocess edilir ve Python fonksiyonlarına client dataset’leri olarak aktarılır. `run_federated_experiment` istemci güncellemelerini serialize edip sunucu benzeri nesneye verir; validation/test değerlendirme satırları yerel shard nesnelerinde tutulup confusion özetleriyle raporlanır. Bu yazılım protokolü, ayrı makineler/işlemler arasında gerçek veri izolasyonu veya güvenli toplulaştırma kanıtı değildir. Clean E2’de `privacy.mode=locality` kullanılacaksa bunu DP veya uçtan uca gizlilik garantisi olarak adlandırmamak gerekir.

## 6. Nyström, landmark ve preprocessing güvenilirliği

Clean artifact akışı train-only scaler/PCA uyumunu ve test split’inden ayrı dönüşümü sağlayabilir. Clean YAML landmark kaynağını `synthetic` olarak belirler; sentetik landmark’lar train/validation/test satırlarından seçilmediği için testten landmark seçimi sızıntısı beklenmez. Fakat önerilen temiz E2 koşusu henüz çalıştırılmadı ve landmark/transform hash’i yoktur. E1 clean hash’leri Nyström hash’i yerine geçmez. E2 runner, run başlamadan önce oluşturulacak landmark/transform hash’ini, kaynak protokolünü ve train-only dönüşüm hash’ini manifestte yazmalı; test hash’lerinin bu üretime girmediğini göstermelidir.

## 7. Cache, runner ve çıktı güvenliği

### Mevcut runner’lar

1. `scripts/run_rare_class_e2_pilot.py`, modül düzeyinde `results/academic_e2_rare_class_seed42_20261019` dizinini sabitler ve `mkdir(exist_ok=False)` çağırır; eski YAML’yi yükler, clean NPZ yolunu seçmez, `--config`, `--output`, `--dry-run` veya `--execute` arayüzüne sahip değildir. Tarihî çıktı klasörü zaten mevcut olduğundan script tekrar çağrılırsa normalde `mkdir` aşamasında durur; bu fail-closed davranış doğru clean çalışma desteği sağlamaz.
2. `run_experiments.py` `--config` ve `--results-dir` kabul eder; ancak model koşusu için `--dry-run` / açık `--execute` kapısı yoktur. Çıktı ve log dizinlerini komutun başında oluşturur; mevcut klasörlerde CSV/artifact dosyaları yazılabilir/üzerine yazılabilir. Bu yüzden clean E2 için yeterli güvenlik sınırları yoktur.
3. `src/data_pipeline.py` clean config verildiğinde NPZ’den yükleme ve train-only preprocessing yolunu destekler; clean loader tek başına koşu izolasyonu, E2 parametre doğrulaması, output fail-if-exists veya eski E2 artifact’lerini dışlama sağlamaz.
4. E1 için `src/clean_e1_runner.py` içinde güvenli bir runner vardır; bunun E2’yi de güvenli şekilde çalıştırdığı varsayılamaz.

> **Önerilen çıktı dizini** `results/clean_revalidation/e2_rare_seed42/` bu preflight sırasında mevcut değildir. Bu yalnızca hedefin şu an boş olduğunu gösterir; runner’ın bu yolu güvenle oluşturacağını veya yazma sırasında koruyacağını garanti etmez.

### Cache durumu

Clean `build_quantum_dataset` yolu explicit `train.npz`, `validation.npz`, `test.npz` dosyalarını açar ve preprocessing’i aynı invocation’da yeniden fit eder; bu yol tarihî `sampled_splits.npz`’yi yüklemez. Buna karşılık tarihî E2 runner clean config’i kullanmadığı için kaynak CSV örnekleme akışına gider. Master runner clean YAML’ye geçirilebilse de dry-run/fail-if-exists izolasyonu yoktur; ayrıca E2 wrapper’ının merkezi Nyström kontrolünü kurduğu kanıtlanmamıştır. E2 için ayrı ve denetlenebilir bir cache allowlist’i bulunmadığından eski checkpoint/kernel artifact’lerinin devre dışı kaldığını bir clean koşu manifestiyle göstermek mümkün değildir.

## 8. Gerekli minimum düzeltmeler

Bu rapor kapsamında kod değiştirilmedi. E2’yi `READY` yapmadan önce minimum olarak:

1. E1 clean runner’dan bağımsız, E2’ye özgü bir runner eklenmeli; açık `--config`, `--seed`, `--output`, `--dry-run` ve `--execute` gerektirmeli. Varsayılan davranış yalnızca doğrulama olmalı.
2. Sadece allowlist’teki `configs/academic_rare_class_clean.yaml` ve `rare_class/seed_42` NPZ’leri kullanılmalı; her artifact, clean manifest, source hash kayıtları, sample hash’leri, feature sırası, sınıf destekleri ve split ayrıklığı doğrulanmalı.
3. E1 clean seed42 artefact SHA-256 değerleriyle aynı splitlerin kullanıldığı çalışma öncesi ve çalışma sonrası manifestte doğrulanmalı.
4. Tarihî cache/checkpoint/kernel dosyalarını yükleyen kod yolu kapatılmalı; clean koşu bütün preprocessing, kernel/Nyström dönüşümü ve model durumunu yeni çıktı dizininde üretmeli.
5. Çıktı yolu yalnızca `results/clean_revalidation/e2_rare_seed42/` allowlist’inde kabul edilmeli; dizin varsa fail-closed olmalı. Tarihî E2 dizinine yazma yolları reddedilmeli.
6. Hangi E2 referansının yeniden üretileceği seçilmeli: ilk pilotun rank8/2-round protokolü mü, yoksa üç-seed aggregation referansının rank16/subsample64/LR0.20/3-epoch/en çok 5-round protokolü mü? İkinci tercih edilirse iki aggregation kolu ve merkezi Nyström rank-16 kontrolü aynı temiz split, landmark ve dönüşüm hash’lerini paylaşmalı. İlk pilot aynen korunacaksa yalnızca subsample=64 sınıf kapsama düzeltmesinin planlı fark olduğu açıkça yazılmalı.
7. İstemci partition indeks hash’leri, katılım çizelgesi, aggregation ağırlıkları, optimizer/regularization, checkpoint kuralı, validation/test değerlendirme sırası ve dokuz sınıfın metric label scope’u kaydedilmeli. Test yalnızca seçim/durdurma kararı sabitlendikten sonra okunmalı.
8. Dry-run gerçek kernel hesabı, scaler/PCA fit’i, output mkdir’i veya model eğitimi yapmamalı; sadece dosya/konfigürasyon/fingerprint ve yürütme planı doğrulamalı.

## 9. PASS / PARTIAL / FAIL değerlendirmesi

| Kontrol | Durum | Kanıt / açıklama |
|---|---|---|
| Clean Rare seed42 NPZ’leri var ve boyutları doğru | PASS | Clean artifact dosyaları ve E1 run manifest SHA’ları; 600×46, 1.000×46, 5.000×46 |
| Clean splitler arası ve split içi duplicate kontrolü | PASS | `load_clean_split` kanonik ID’leri tekilleştiriyor; E1 manifestinde split overlap 0 |
| Kaynak fingerprint kayıtları E1 ile aynı | PASS | Clean manifest kaynak hash’leri E1 clean run manifestindeki hash’lerle eşleşiyor; bu geçişte CSV’ler yeniden hash’lenmedi |
| Önerilen E2 verisi E1 clean Rare seed42 ile aynı | PASS | Üç NPZ SHA-256’sı birebir aynı; sınıf sırası aynı |
| Tarihî E2 sonuçları clean veriyle üretilmiş | FAIL | Eski manifestte test Malware=89; clean E1’de 88; tarihî split hash’leri eski sampler/artifact’lerine ait |
| Clean config ile E2 amaçlanan nihai protokol uyumu | PARTIAL | İlk pilotun çoğu ayarıyla uyumlu, `kernel_subsample` bilinçli 8→64 değişmiş; rank/round/optimizer diğer E2 aşamalarından farklı |
| Clean dataset loader desteği | PASS | `build_quantum_dataset` clean NPZ yolunu, schema/kimlik/ayrıklık kontrollerini ve train-only preprocessing’i uygular |
| E2 için secure dry-run ve execute izni | FAIL | E2 pilot runner ve master runner bu emniyet kapılarını sağlamıyor |
| Eski cache/checkpoint ve sonuçlardan bağımsız run | FAIL | E2 runner’ın fail-if-exists/output allowlist/cache izolasyonu yok; tarihî custom runner eski output/config’e sabit |
| E1/E2 merkezi-federatif algoritma eşdeğerliği | FAIL | Full-kernel SVC ile federatif Nyström özellik + SGD doğrusal SVM farklı kernel temsili ve optimizasyon hedefleri kullanır |
| Sentetik landmark’ların testten bağımsız kaynağı | PARTIAL | Config/manifeste göre synthetic; temiz E2 için landmark/transform hash ve run kanıtı henüz yok |
| İstemci satır indekslerinin bütün kollarda eşleşmesi | PARTIAL | Eski E2 script’inde açık assertion var; clean koşu için henüz uygulanıp kaydedilmedi |
| Validation/test’in eğitim ve seçimden ayrılması | PARTIAL | Kod yolu train-only preprocessing ve final test sağlar; iki E2 runner protokolünde checkpoint kuralı farklı ve clean run henüz yok |
| Gerçek client/process veri izolasyonu | FAIL (claim boundary) | Tek süreçli simülasyon; ayrı makine/işlem sınırı veya secure aggregation yok |

## 10. Nihai karar

### E2 READY / NOT READY

**NOT READY.** Clean seed42 veri paketi doğrulanmış ve E1 clean Rare ile byte-level aynı dosyalardır. Fakat E2 için bunları kullanan güvenli bir runner yok; tarihî script eski CSV sampling config’ine ve mevcut tarihî sonuç dizinine sabitlenmiş, master runner ise dry-run/execute ve fail-if-exists garantileri sağlamıyor. Ek olarak clean YAML ilk pilotla bazı yönlerden uyumlu olsa da son üç-seed E2 referansıyla rank, round, LR, local epoch ve karşılaştırılan aggregation kolları bakımından uyuşmuyor. Bu karar veri paketinin kusurlu olduğu anlamına gelmez; clean E2 çalışma yolunun ve kesin E2 protokolünün henüz güvenli/metodolojik olarak bağlanmadığı anlamına gelir.

**Bu preflight’ta eğitim başlatılmadı.** Önerilen çıktı dizini `results/clean_revalidation/e2_rare_seed42/` boş bulundu. E1 ile aynı clean artifact’lerin kullanılması teknik olarak mümkün; ancak E2 deneyi ancak E2’ye özgü fail-closed dry-run/execute runner ve seçilmiş parametre protokolü hazırlandıktan sonra başlatılmalıdır.

### İncelenen başlıca dosyalar

- `CLEAN_EXPERIMENT_REVALIDATION_PLAN.md`
- `E1_CLEAN_RARE_THREE_SEED_COMPARISON.md`
- `E1_NATURAL_CLEAN_SEED42_RESULTS_REPORT.md`
- `configs/academic_rare_class_clean.yaml`, `configs/academic_rare_class.yaml`
- `scripts/run_rare_class_e2_pilot.py`, `run_experiments.py`
- `src/data_pipeline.py`, `src/clean_data_protocol.py`, `src/clean_e1_runner.py`
- `src/experiments.py`, `src/federation.py`, `src/quantum_kernel.py`, `src/config.py`, `src/metrics.py`
- `results/academic_e2_rare_class_seed42_20261019/` E2 manifestleri ve çıktıları
- `results/e2_subsample_fix_seed42_20261020/manifest.json`, `report.md`
- `results/e2_multiseed_aggregation_seed42_123_20261020/manifest.json`, `report.md`, seed-42 `metrics.json`
- `results/clean_data_validation/rare_class/seed_42/manifest.json`
- `results/clean_revalidation/e1_rare_seed42/run_manifest.json`

