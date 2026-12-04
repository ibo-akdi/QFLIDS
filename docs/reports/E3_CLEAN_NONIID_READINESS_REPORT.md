# E3 Clean Non-IID Deneyi — Readiness Raporu

**Karar: READY — yalnızca hazırlık/readiness. Gerçek E3 eğitimi başlatılmadı.** Bu rapor bir sonuç raporu değildir. 12 seed–alpha koşulunda clean veri, preprocessing ve indeks tabanlı Dirichlet partition kontrolleri yapıldı; kuantum kernel veya Nyström landmark hesabı, model eğitimi ve sonuç üretimi yapılmadı.

## 1. Tarihî E3 protokolü

Tarihî protokolün esas kanıtı `scripts/run_e3_noniid_pilot.py`, `scripts/run_e3_noniid_multiseed.py` ve seed-42 pilotunun `results/e3_noniid_pilot_seed42_20261020/run_manifest.json` dosyasıdır. Bu kaynaklar E3 için şu değerleri doğruluyor:

| Ayar | Tarihî E3 değeri | Kanıt |
|---|---:|---|
| Train / validation / test | 600 / 1.000 / 5.000 | Pilot `run_manifest.json`; iki E3 runner |
| İstemci | 3; tüm istemciler katılıyor | İki runner; `FedQKSVMServer` kurulum çağrıları |
| Dirichlet alpha | 0,1; 0,5; 1,0; 10,0 | İki runner ve pilot manifesti |
| Partition | Sınıf başına ayrı Dirichlet çekilişi (`dirichlet_partition`) | Runner çağrıları; `src/data_pipeline.py::dirichlet_partition` |
| Seed politikası | Her seed-alpha partition için aynı seed değeri `dirichlet_partition(..., seed=seed)` fonksiyonuna aktarılıyor; NumPy `default_rng(seed)` kullanıyor | Çok seed runner ve `src/data_pipeline.py` |
| Aggregation kolları | `fed_sample`, `fed_class_noise` | Pilot manifesti ve iki E3 runner |
| Aggregation katsayıları | İki kolda da sınıf ve kalite üsleri 0,5 | E3 runner’ları |
| Optimizer / yerel bütçe | SGD; 3 local epoch; learning rate 0,20; regularization 0,20; C=5; Crammer–Singer | Pilot manifesti ve E3 runner’ları |
| Quantum / Nyström | Sabit dört kübitli fidelity kernel; rank/azami landmark 16; kernel subsample 64; synthetic landmark | Pilot manifesti ve E3 runner’ları |
| Gürültü / gizlilik modu | Quantum noise kapalı; `locality` etiketi | E3 runner’ları |
| Round / katılım | En fazla 5 round; 3/3 istemci her round | E3 runner’ları |
| Checkpoint seçimi | Validation fixed-9 Macro-F1; tarihî E3 eşitlikte önceki round | `run_e3_noniid_pilot.py`, `run_e3_noniid_multiseed.py` |
| Test değerlendirmesi | Checkpoint seçimi tamamlandıktan sonra; test tuning için kullanılmıyor | E3 runner açıklamaları ve kod akışı |

Aggregation isimlerinin anlamı isimlerinden çıkarılmadı. `src/federation.py::compute_aggregation_weights` içindeki mevcut tanım: `fed_sample` yalnızca örnek sayısını; `fed_class_noise` ise örnek sayısı × sınıf kapsamı^0,5 × yapısal kernel kalite^0,5 bileşenlerini kullanıp ağırlıkları normalize eder. Buradaki `quality` fiziksel quantum-noise ölçümü değildir. E3 ve E2 runner’ları aynı iki isimle aynı server aggregation API’sini çağırıyor. Bununla birlikte tarihî E3 manifestlerinde kaynak commit/aggregation implementation hash’i bulunmadığı için eski çalıştırmadaki kaynak ağacının bugünküyle bayt düzeyinde aynı olduğu doğrulanamıyor.

### Tarihî E3 ile clean E3 arasındaki ayrım

Tarihî E3 pilotu `academic_e1_rare_class_seed42.../sampled_splits.npz` ve önceden oluşturulmuş rank-16 özellik/map artifact’ini kullandı. Çok seed runner’ı da eski E2 `sampled_splits.npz` dosyalarına ve o dönemki map hash’lerine bağlandı. Yeni clean E3, bunları **tekrar üretmez**: seed’e karşılık gelen E1 Rare-Class Clean artifact’lerini, E1 train-only preprocessing nesnesini ve E2 clean’deki ortak federatif optimizer/model ayarlarını kullanıp yalnızca train istemci partition’ını alpha ile değiştirir. Bu, tarihî sonuçların yeniden koşusu değil, E2 tabanlı kontrollü clean revalidation’dır.

Diğer doğrulanmış farklar:

- Tarihî E3 runner’ları sentetik landmark sınırının üst ucunu `np.pi` olarak geçiriyor. E2 clean preprocessing kimliği ise `3.14159265358979` değerine sabitlenmişti. Clean E3 ikinci değeri kullanır; preprocessing ve model giriş protokolü E1/E2 clean ile eşleşir.
- Tarihî E3 checkpoint eşitliğinde önceki round’u seçiyordu. Clean E3, E2 clean protokolünü koruyarak **validation fixed-9 Macro-F1**, ardından validation Balanced Accuracy, ardından daha az round kuralını kullanır.
- Tarihî E3 raporlamasında her alpha için merkezi Nyström SVC kontrolü de vardı. Yeni runner yalnızca iki federatif aggregation kolunu içeriyor; clean E2’de aynı seed/split için merkezi Nyström SVC kontrolü zaten mevcut. Böylece temiz E3’te alpha’ya bağlı olmayan merkezi kontrolü 12 koşulda gereksizce tekrarlamıyor. Bu da clean protokolün tarihî E3 paketinden açık bir kapsam farkıdır.
- `configs/non_iid.yaml` eski/genel yapılandırması, çalıştırılmış E3 protokolünün otoritatif kaynağı değildir: binary görev, farklı örnek sayıları ve kernel subsample 60 gibi varsayılanları taşır. E3 runner’ları gerçekte `academic_rare_class.yaml` ile 600/1.000/5.000 örnekleri ve subsample 64’ü kullanıp deney değerlerinin bir kısmını kodda açıkça sabitler. Clean koşular için bu nedenle yeni, E3’e özel YAML oluşturuldu.

Sonuç olarak tarihî E3 parametreleri kod ve pilot manifestiyle belirlenebiliyor. Yeni clean çalışmanın hedefi de belirsiz bırakılmadı: tarihî sonucu birebir kopyalamak değil, E2 clean ile eşleşmiş bir non-IID karşılaştırmasıdır.

## 2. Clean E3 için sabitlenen protokol

Yeni config: [`configs/e3_clean_noniid_reference.yaml`](configs/e3_clean_noniid_reference.yaml). Yapılandırmada seed allowlist’i 42/123/2026, alpha allowlist’i 0,1/0,5/1/10, üç istemci, beş round, SGD, üç local epoch, 0,20 learning rate, 0,20 regularization, rank 16, kernel subsample 64, synthetic landmarks, dört kübit ve iki aggregation kolu açıkça tanımlıdır. Config’in SHA-256 değeri: `fa220505034e86b8ddb160a13452672ddbc410814daad9c2de97acc304246aa5`.

E3 runner’ı [`src/clean_e3_runner.py`](src/clean_e3_runner.py), CLI [`scripts/run_clean_e3.py`](scripts/run_clean_e3.py) olarak eklendi. CLI `--config`, `--seed`, `--alpha`, `--output` ve zorunlu olarak birbirini dışlayan `--dry-run` / `--execute` seçeneklerini ister. Config, seed, alpha ve output yolları allowlist ile kontrol edilir; output seed-alpha ile birebir eşleşmezse ya da mevcutsa işlem reddedilir. IID fallback yoktur: partition doğrudan `src.data_pipeline.dirichlet_partition` ile kurulur. Legacy CSV, cache, checkpoint veya E1/E2 sonuç dizinine fallback bulunmaz.

Dry-run yalnızca clean artifact ve kaynak fingerprint doğrulaması, E1 manifest/preprocessor kimliği ve train-only transform eşitliği, deterministik **satır indeksli** Dirichlet partition üretimi ve partition istatistiklerini yapar. Model kernel’i, quantum kernel matrisi, Nyström landmark/map’i, output klasörü veya deney sonucu üretmez. İki aggregation kolu aynı `partition_indices` nesnesini paylaşacak biçimde tek partition oluşturur. Gerçek `--execute` kolunda E2’nin validation checkpoint provenance yardımcıları kullanılır; seçili checkpoint, checkpoint dosya hash’i, model-state hash’i ve testte kullanılan state doğrulanır. Her round’ın kaydedilen etkin Nyström rank’ının 16 olması da execute doğrulamasıdır. Bu aşamada bu kernel/rank execute kontrolleri **çalıştırılmadı**.

## 3. Clean veri ve preprocessing doğrulaması

Her seed için `results/clean_data_validation/rare_class/seed_{42,123,2026}/` artifact’leri doğrulandı. E1 clean `run_manifest.json`, clean sampling manifesti, kaynak CSV SHA-256 fingerprint’leri, NPZ fingerprint’leri, feature/label kimliği, sınıf sırası ve E1 preprocessing artifact’i denetlendi. Her seed’in clean NPZ kimlikleri ve E1 artifact hash’leri, ilgili E1 tamamlanmış manifestiyle eşleşti.

| Seed | Train / val / test | E1 preprocessing SHA-256 | Train-only / transform-only eşitliği | Split overlap |
|---:|---|---|---|---|
| 42 | 600×46 / 1.000×46 / 5.000×46 | `eeb9e61955c470e70157e6cb5c5920f3bbefe00c56da22c2f344e2fc2f4d1644` | Train/validation/test 4 bileşen dönüşümleri E1 encoded artifact’iyle bit düzeyinde aynı | 0 / 0 / 0 |
| 123 | 600×46 / 1.000×46 / 5.000×46 | `fe9b5ee655c075f4c60dc7c6e3bbceabee59f27de1d7364694483cbeaf14b6d6` | Train/validation/test 4 bileşen dönüşümleri E1 encoded artifact’iyle bit düzeyinde aynı | 0 / 0 / 0 |
| 2026 | 600×46 / 1.000×46 / 5.000×46 | `db9ce7b6f2cb06526cd952855a75e8ef986788c800f5bdda4cab63d63bb7136d` | Train/validation/test 4 bileşen dönüşümleri E1 encoded artifact’iyle bit düzeyinde aynı | 0 / 0 / 0 |

Her split için E1’de train üzerinde fit edilmiş preprocessor yalnızca `transform` amacıyla kullanıldı. PCA’nın train örnek sayısı 600, feature şeması 46 ham özellik ve sınıf sırası sabit dokuz kategoridir: Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware. Test Malware desteği seed 42 için 88 olarak yeniden doğrulandı. Clean artifact’ler değiştirilmedi.

## 4. Dirichlet partition yöntemi ve heterojenlik ölçümleri

`src/data_pipeline.py::dirichlet_partition` her global sınıfın indekslerini ayrı karıştırır; sınıf (c) için istemci payları `Dirichlet(alpha, ..., alpha)` dağılımından çekilir ve sınıfa ait satırlar bu paylara göre bölünür. Rastgele üreteç `np.random.default_rng(seed)` ile başlatılır. Aynı seed-alpha girişi deterministiktir. Her train indeksinin bir ve yalnız bir istemciye atanması doğrulandı. Aggregation kolları yeniden partition üretmez; aynı index listelerini alır.

İstatistik tanımları:

- Global oran: (q_c=N_c/N); istemci oranı: (p_{k,c}=n_{k,c}/n_k).
- İstemci entropisi: (H(p_k)=-\sum_c p_{k,c}\ln p_{k,c}); raporlanan normalize entropi (H(p_k)/\ln 9). Toplu değer istemci örnek sayısıyla ağırlıklıdır.
- İstemci-global JSD: (JSD(p_k,q)=\frac12 KL(p_k\|m_k)+\frac12 KL(q\|m_k)), (m_k=(p_k+q)/2). KL ve JSD doğal log kullanır; birim nat’tır. Toplu JSD yine (n_k/N) ağırlıklı ortalamadır.
- İstemci boyut CV: üç istemci boyutunun nüfus standart sapması / ortalaması.
- Eksik istemci-sınıf çifti, ilgili istemcide sıfır support olan sınıfların toplam sayısıdır.
- Partition fingerprint’i seed, alpha ve istemci başına sıralı indeks listelerinin canonical JSON SHA-256’sıdır.

Heterojenlik ölçümleri alpha’dan türetilmiş sabitler değildir; gerçekleşen partition’dan hesaplanır. Daha küçük alpha genel olarak daha büyük dengesizlik beklentisi taşır; tek tek seed ve alpha sonuçlarının JSD/CV bakımından monoton sıralanacağı varsayılmamıştır.

### 12 seed-alpha dry-run özeti

Her satırda istemci örnek sayıları `C0/C1/C2` sırasındadır. `JSD` ve entropi yukarıdaki tanımlarla hesaplanmıştır. `Missing` eksik istemci-sınıf çifti; `small` kernel subsample 64’ten küçük istemci numaralarıdır. Her koşulda global train 600 satırın tamamı tam bir kez kapsandı, tekrarlı indeks yoktu, boş istemci/rebalance yoktu, output mevcut değildi ve training başlamadı.

| Seed | Alpha | İstemci N: C0/C1/C2 | Missing | Ağırlıklı JSD (nat) | Ağırlıklı normalize H | Boyut CV | <64 istemci | Partition SHA-256 (önek) | Durum |
|---:|---:|---|---:|---:|---:|---:|---|---|---|
| 42 | 0,1 | 318 / 169 / 113 | 9 | 0,142556 | 0,430176 | 0,432570 | — | `48312b81657f18dc` | PASS |
| 42 | 0,5 | 284 / 228 / 88 | 3 | 0,078502 | 0,518995 | 0,412149 | — | `63b747e6dac43587` | PASS |
| 42 | 1,0 | 103 / 215 / 282 | 1 | 0,035792 | 0,586301 | 0,369211 | — | `b397a5a0c2159a17` | PASS |
| 42 | 10,0 | 226 / 181 / 193 | 0 | 0,003995 | 0,643735 | 0,095132 | — | `3d63743a7e77cbfc` | PASS |
| 123 | 0,1 | 121 / 31 / 448 | 10 | 0,149771 | 0,389553 | 0,895852 | C1 | `0b9e4a1eda648542` | PASS* |
| 123 | 0,5 | 236 / 73 / 291 | 2 | 0,025498 | 0,606289 | 0,462835 | — | `20767001278dead8` | PASS |
| 123 | 1,0 | 162 / 359 / 79 | 1 | 0,039705 | 0,578352 | 0,587126 | — | `870f115855f77594` | PASS |
| 123 | 10,0 | 163 / 190 / 247 | 0 | 0,008313 | 0,636086 | 0,175071 | — | `0fd834d3036926a2` | PASS |
| 2026 | 0,1 | 104 / 18 / 478 | 11 | 0,135192 | 0,420042 | 0,998432 | C1 | `0375aa9e11d6e9bc` | PASS* |
| 2026 | 0,5 | 58 / 119 / 423 | 3 | 0,066841 | 0,529116 | 0,798196 | C0 | `b613dce1caad4b05` | PASS* |
| 2026 | 1,0 | 292 / 162 / 146 | 1 | 0,099292 | 0,491704 | 0,326905 | — | `7747bf960c23e410` | PASS |
| 2026 | 10,0 | 311 / 154 / 135 | 0 | 0,011842 | 0,629176 | 0,394356 | — | `7435182aad8ee040` | PASS |

`*` Küçük istemci notu: 31, 18 ve 58 satırlı istemcilerde mevcut `FedQKSVMClient._get_subsample_idx` `n <= kernel_subsample` kolunu kullanarak **mevcut tüm yerel satırları** seçiyor. Veri çoğaltma veya yeniden dağıtım yoktur. Bu kolda kernel subsample sayısı 64 değil, istemcide var olan satır sayısıdır; bu durum gerçek eğitim manifestinde ayrıca kaydedilmelidir. Üç gözlem için algoritmanın train başarımı/kararlılığı henüz yürütülerek test edilmedi; bu readiness sadece kod yolunun açık ve mevcut satırlarla çalışabilir olduğunu gösterir.

### İstemci başına sınıf destekleri

Her vektörde sınıf sırası `[Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware]` biçimindedir. Vektörlerin toplamı tabloda belirtilen istemci N değeridir. Bu tablo seed-alpha partition’larının gerçekleşen sınıf bileşimini gösterir; dokuz sınıfın her istemcide bulunması zorunlu tutulmamıştır.

| Seed | Alpha | C0: N; sınıf support vektörü | C1: N; sınıf support vektörü | C2: N; sınıf support vektörü |
|---:|---:|---|---|---|
| 42 | 0,1 | 318; `[9,241,0,0,0,19,49,0,0]` | 169; `[0,114,26,12,0,0,0,8,9]` | 113; `[1,1,38,18,50,1,1,2,1]` |
| 42 | 0,5 | 284; `[8,189,10,4,3,15,48,0,7]` | 228; `[0,163,26,23,10,3,0,2,1]` | 88; `[2,4,28,3,37,2,2,8,2]` |
| 42 | 1,0 | 103; `[3,24,26,19,9,14,3,0,5]` | 215; `[6,163,13,3,5,4,16,1,4]` | 282; `[1,169,25,8,36,2,31,9,1]` |
| 42 | 10,0 | 226; `[3,134,26,17,16,4,20,4,2]` | 181; `[3,113,22,6,10,5,15,3,4]` | 193; `[4,109,16,7,24,11,15,3,4]` |
| 123 | 0,1 | 121; `[4,5,63,0,45,0,0,4,0]` | 31; `[0,0,0,0,3,19,0,0,9]` | 448; `[6,351,1,30,2,1,50,6,1]` |
| 123 | 0,5 | 236; `[4,96,43,5,29,7,36,7,9]` | 73; `[1,39,7,6,11,5,4,0,0]` | 291; `[5,221,14,19,10,8,10,3,1]` |
| 123 | 1,0 | 162; `[8,53,9,10,28,13,32,1,8]` | 359; `[0,272,32,17,15,4,17,1,1]` | 79; `[2,31,23,3,7,3,1,8,1]` |
| 123 | 10,0 | 163; `[2,73,24,11,23,5,19,2,4]` | 190; `[4,107,24,9,16,6,18,4,2]` | 247; `[4,176,16,10,11,9,13,4,4]` |
| 2026 | 0,1 | 104; `[0,0,63,29,1,0,0,2,9]` | 18; `[9,0,0,0,0,0,9,0,0]` | 478; `[1,356,1,1,49,20,41,8,1]` |
| 2026 | 0,5 | 58; `[1,0,8,0,2,4,35,6,2]` | 119; `[8,46,3,17,32,5,4,0,4]` | 423; `[1,310,53,13,16,11,11,4,4]` |
| 2026 | 1,0 | 292; `[5,247,5,14,8,4,2,2,5]` | 162; `[0,4,56,12,34,12,35,7,2]` | 146; `[5,105,3,4,8,4,13,1,3]` |
| 2026 | 10,0 | 311; `[2,222,27,13,18,6,17,3,3]` | 154; `[3,71,28,11,14,7,12,4,4]` | 135; `[5,63,9,6,18,7,21,3,3]` |

## 5. Alpha ile gerçekleşen heterojenliğin ilişkisi

Üç seed’in betimsel ortalama ağırlıklı JSD değerleri alpha 0,1 için 0,142506; 0,5 için 0,056947; 1,0 için 0,058263; 10,0 için 0,008050 nat’tır. Alpha 0,1 her seed’de gözlenen en yüksek ağırlıklı JSD ve en çok eksik istemci-sınıf çiftiyle eşleşti; alpha 10,0 en düşük JSD ve sıfır eksik çift üretti. Buna karşılık alpha 0,5 ile 1,0 sıralaması seed’e göre değişti: seed 2026’da alpha 1,0 JSD’si alpha 0,5’ten yüksektir. İstemci boyut CV’si de her seed içinde alpha yükseldikçe monoton düşmedi.

Bu değerler sadece belirlenen 12 seed-alpha partition’ına aittir. Alpha’nın teorik etkisini veya bütün olası partition’larda monoton ilişkiyi kanıtlamaz. Sınıf eksikliği ve JSD, birbirini tamamlayan ölçümlerdir: yalnızca alpha etiketi değil, gerçekleşen oranlar ve istemci boyutları raporlanmalıdır.

## 6. E2 clean ile karşılaştırılabilirlik

Clean E2 ile ortak tutulabilenler: seed başına aynı E1 Rare-Class Clean train/validation/test artifact’leri; 46→4 train-only preprocessing; sabit dokuz sınıf ve fixed-9 metrik tanımları; sabit dört kübit kernel kod yolu; synthetic rank-16 Nyström; subsample 64; C=5; üç istemci; SGD / 3 epoch / learning rate 0,20 / regularization 0,20 / Crammer–Singer; beş round; `fed_sample` ve `fed_class_noise`; validation Macro-F1 checkpoint seçimi ve testin yalnız seçilmiş checkpoint için kullanımı.

E3’te E2’den kasıtlı tek eğitim-verisi değişkeni client train index partition’ıdır: E2 sınıf-tabakalı IID, E3 sınıf bazında Dirichlet(alpha). İstemci partition’ı ve alt örneklem sınıf destekleri doğal olarak değişir. E3’ün validation eşitlik bozma kuralı E2’ye uyum için ek Balanced Accuracy tie-break kullanır. Merkezi Nyström SVC bu runner’da tekrar edilmiyor; mevcut temiz E2 merkezi kontrolü ayrı kalır. Tarihî E3’le ise kaynak split, preprocessing, map üst sınırı, checkpoint tie-break ve merkezi kontrol kapsamı farklıdır; bu yüzden temiz E3 sonucu tarihî E3’le aynı deney sonucu gibi birleştirilmemelidir.

E2’nin üç seed sonuçlarındaki tarihî aggregation metrikleri E3 clean sonuçları yerine kullanılamaz: E2 IID’dir. Bu readiness aşamasında E3 performans metriği yoktur ve alpha’ya göre model başarımı hakkında çıkarım yapılmamıştır.

## 7. Küçük istemci ve eksik sınıf davranışı

12 partition’da bütün istemciler boş olmayan; 3 istemci boyutu da en az 18’dir. Mevcut `dirichlet_partition` kaynak kodu yalnızca tamamen boş istemci oluşursa en büyük istemciden tek satır taşıyıp hareketi `forced_rebalance` alanına kaydeder. Bu 12 belirli partition’ın hiçbirinde bu işlem olmadı. E3 config bu kuralı gizlemez; ileride boş istemci oluşursa kayıtsız yeniden dağıtım yapılmaması için manifestte taşınan satırın kaydı korunmalıdır. Bu işlem yeni bir örnek üretmez ancak partition’ı az da olsa değiştirir; böyle bir koşu ayrıca görünür biçimde raporlanmalıdır.

İstemcide bulunmayan sınıflar için sentetik/tekrarlı örnek eklenmez. Model 9 çıkış sınıfını korur, yerel gradient sadece mevcut etiketleri görür. `fed_class_noise` sınıf kapsamını weight bileşenine dahil eder; `fed_sample` yalnız örnek sayısıyla ağırlıklandırır. Alpha 0,1’de 9–11 eksik istemci-sınıf çifti var; bu, nadir sınıfların belirli istemcilerin yerel güncellemesinde hiç temsil edilmemesine yol açar. Etkinin nihai modele yönü ancak eğitim sonrası testle belirlenebilir.

## 8. Checkpoint, kernel ve run provenance

Execute akışında her aggregation alt dizininde validation tarafından seçilen checkpoint saklanacak ve checkpoint dosyası SHA-256’sı, seçilen round, config/clean/E1 manifestleri, partition fingerprint’i ve data fingerprint’iyle bağlanacaktır. E2’deki `validate_selected_checkpoint`, `validate_checkpoint_kernel_provenance` ve `resolve_final_test_state_provenance` kontrolleri çağrılır; seçilmiş model-state hash’i testte kullanılan state ile aynı değilse koşu başarısız sayılır. Her iki aggregation kolu için partition fingerprint, landmark hash’i, Nyström transform hash’i ve initial-state hash’i karşılaştırılır. Kernel map’i farklı çıkarsa koşu başarılı olarak işaretlenmez.

Dry-run’da sentetik landmark veya transform üretilmedi. Dolayısıyla gerçek landmark/transform SHA-256 ve etkin rank 16 henüz deney çıktısı olarak doğrulanmadı. Kod seed ve aralığı aynı olan sentetik landmark başlangıcını kullanır; execute sırasında alt manifestler aynı seed-alpha koşulundaki iki kolu karşılaştırır ve tüm round’larda etkin rank 16’yı şart koşar. Kernel/map hash’lerinin alpha koşulları arasında fiilen eşitliği model çalıştırmaları tamamlandığında manifestler üzerinden ayrıca görülebilir.

`privacy.mode=locality` bir DP veya secure aggregation garantisi değildir. İstemci ve server aynı Python sürecinde simüle edilir. Bu E3 hazırlığı gerçek süreç/cihaz izolasyonunu ya da fiziksel ağ gizliliğini sınamaz.

## 9. Cache ve output izolasyonu

Her seed-alpha koşulu için ayrı ve sabit output hedefi kullanılır: `results/clean_revalidation/e3_rare_seed{seed}_alpha{alpha}/`. Her koşunun içinde `fed_sample/` ve `fed_class_noise/` alt klasörleri oluşturulur. Run sırasında hedef dizin yoksa create-new yapılır; mevcutsa fail-closed olur. Kısmi koşu otomatik sürdürülmez. Dry-run hedef dizini oluşturmaz.

12 hedefin tamamı son toplu preflight sırasında mevcut değildi. E1/E2 ve tarihî E3 dizinlerine yazma yolu yoktur. `legacy_cache_used=false`; E1 preprocessing dosyası yalnız referans doğrulaması için okunur. E3 çıktıları bu görevde üretilmedi.

## 10. Test ve dry-run sonuçları

Yeni `tests/test_clean_e3_runner.py` testleri allowlist, alpha başına output mapping, dört alpha için deterministik Dirichlet partition, satırların tam-bir-kez kapsanması, duplicate/missing satır reddi, küçük istemci/heterojenlik metadata’sı, geçersiz seed-alpha, config/output mismatch, IID fallback’in config’te reddi ve `--dry-run` sırasında `execute_run` çağrılmamasını kapsar.

| Kontrol | Sonuç |
|---|---:|
| E3 odaklı testler | 13 passed |
| Tam regresyon: `pytest tests -q` | 234 passed, 1 warning, 72,84 s |
| Warning | Mevcut `test_federation_calibration.py` içinde scikit-learn “y_pred contains classes not in y_true” uyarısı; test geçti |
| Seed-alpha dry-run | 12/12 PASS |
| Dry-run training/kernel/landmark/output üretimi | Yapılmadı |

12 koşulun her birinde clean artifact ve E1 preprocessing doğrulaması geçti, split overlap sıfır, 600 train satırı exact partition cover içinde ve output yoktu. `--dry-run` CLI’sı ayrıca seed 42 / alpha 0,1 için çalıştırıldı; 12’li matris son olarak runner’ın aynı `validate_request` ve `dry_run_summary` yollarıyla tek süreçte yeniden doğrulandı.

## 11. Readiness tablosu

| Alan | Sonuç | Gerekçe |
|---|---|---|
| Tarihî E3 temel parametreleri | PASS | Pilot manifesti ve iki run script’iyle doğrulandı; generic `non_iid.yaml` tarihî E3 sanılmadı |
| Clean E3 bilimsel hedefi | PASS, kapsam farkları açık | E2 clean sabitleri + yalnız Dirichlet train partition değişkeni |
| Clean veri / E1 preprocessing | PASS, 3 seed | NPZ/source/manifest/preprocessor ve bit düzeyinde transform kontrolleri |
| Dirichlet mekanizması / alpha | PASS | Doğrudan sınıf-wise fonksiyon çağrısı; 12 deterministic partition, no IID fallback |
| Satır kapsaması / duplicate | PASS | Her partition’da 600 unique index, tüm train tam bir kez |
| Eksik sınıf / küçük istemci yönetimi | PASS, yorumlanmalı | Eksik sınıflar korunur; 3 küçük istemci <64 gerçek veriyle çalışır; boş yok |
| Ortak iki aggregation partition’ı | PASS by construction | Tek index listesi iki yönteme verilir |
| Checkpoint/map provenance | Execute için hazır; henüz denenmedi | E2 doğrulayıcıları ve checkpoint hash kontrolleri bağlandı; dry-run kernel hesaplamadı |
| Odaklı testler | PASS | 13/13 |
| Tam regresyon | PASS | 234 test geçti; tek bilinen sklearn uyarısı |
| Output/cache güvenliği | PASS | 12 yeni output yolunun tümü boş; allowlist/fail-closed |
| Model/metric sonuçları | NOT RUN | İstenen bu aşamada eğitim yasaktı; model performansı hakkında sonuç yok |

## 12. READY kararı ve ilk pilot önerisi

**E3 Clean Non-IID runner hazır: READY. Bu, yalnızca açıkça yetkilendirilecek gelecekteki execute için readiness’tir; hiçbir model veya kernel çalıştırmasının yapıldığı anlamına gelmez.** Clean E3 bilimsel protokolü E2 clean ortak ayarlarını sabitleyip alpha’yı istemci train partition’ında değiştirir. Tarihî E3 ile clean E3 sonuçları ayrı tutulmalıdır.

İlk pilot için öneri: **seed 42, alpha=0,1**, iki aggregation kolu birlikte. Bu en güçlü gözlenen sınıf heterojenliği ve en çok eksik istemci-sınıf çifti olan koşuldur; clean Rare-Class seed 42 E1/E2 artifact’leriyle eşleşir. Başarı ölçütü model skorunun yükselmesi değil, iki kolun aynı partition/landmark/Nyström/init provenance’ını koruması, her round’da validation sabit-dokuz Macro-F1 ve update/weight bilgilerinin kaydı, selected checkpoint’in diske hash’lenmesi, testte aynı selected-state hash’inin kullanılması ve koşunun tamamlanmış manifestidir. Kernel effective rank 16 değilse, aggregation map/partition/start hash’leri ayrışırsa, küçük istemci eğitim kodu hata verirse veya checkpoint-state doğrulaması geçmezse koşu PASS/COMPLETED sayılamaz; otomatik yeniden çalıştırma ya da IID fallback yapılmamalıdır.

## 13. Önerilen execute komutu — çalıştırılmadı

Yalnızca kullanıcı sonraki aşamada açıkça onay verirse, ilk seed-42 / alpha-0,1 pilotu için:

```powershell
.\.venv-py310\Scripts\python.exe scripts/run_clean_e3.py --config configs/e3_clean_noniid_reference.yaml --seed 42 --alpha 0.1 --output results/clean_revalidation/e3_rare_seed42_alpha0.1 --execute
```

Bu komut bu görevde **çalıştırılmadı**. E3 dışında hiçbir deney başlatılmadı.

## 14. Bilimsel sınırlamalar

1. Üç seed aynı CICIoT2023 kaynağından Rare-Class clean örneklemleridir; üç bağımsız veri kümesi değildir. Üç seed istatistiksel üstünlük iddiasını desteklemez.
2. Train 600 satırdır; global sınıf support’ları dengesizdir (Benign 10, DDoS 356, DoS 64, Mirai 30, Recon 50, Spoofing 20, Web 50, BruteForce 10, Malware 10). Özellikle düşük destekli sınıflar bazı client partition’larında hiç görünmez.
3. Seed 123/alpha 0,1 ve seed 2026/alpha 0,1 istemcileri 31 ve 18 satırdır; seed 2026/alpha 0,5 istemcisi 58 satırdır. Bunlar subsample64 bütçesinin altında kalır ve tüm yerel satırlar kullanılır. Eğitim utility etkisi henüz bilinmiyor.
4. JSD, entropy ve CV belirli deterministic partition’ların betimsel ölçümleridir; alpha için genelleme/monotonluk veya model performansının nedensel açıklaması değildir.
5. E3 clean bir tek-süreç yazılım simülasyonudur. `locality` modu DP, secure aggregation veya fiziksel istemci izolasyonu sağlamaz.
6. Bu aşamada quantum kernel/landmark/Nyström hesaplanmadığından etkin rank ve transform hash’i sadece execute aşamasında doğrulanacaktır.
7. Tarihî E3 sonuçları eski sampling/map protokolündedir; mevcut clean protokolle tek sonuç tablosunda birleştirilmemeli, kaynak kodu tam commit hash’iyle pinlenmediğinden birebir tarihî implementation tekrarı olarak sunulmamalıdır.

## Kaynak dosyalar

- Tarihî E3: `scripts/run_e3_noniid_pilot.py`, `scripts/run_e3_noniid_multiseed.py`, `results/e3_noniid_pilot_seed42_20261020/run_manifest.json`, `partition_manifest.json`, `alpha_*_metrics.json`.
- Clean E2 referansı: `configs/e2_clean_rare_seed42_reference_v2.yaml`, `E2_CLEAN_MULTISEED_READINESS_REPORT.md`, `E2_CLEAN_RARE_THREE_SEED_COMPARISON.md`, `src/clean_e2_runner.py`.
- Partition ve aggregation uygulaması: `src/data_pipeline.py::dirichlet_partition`, `src/federation.py::compute_aggregation_weights`, `FedQKSVMClient._get_subsample_idx`, `run_federated_experiment`.
- Clean veri/E1: `configs/academic_rare_class_clean.yaml`, `results/clean_data_validation/rare_class/seed_{42,123,2026}/manifest.json`, `results/clean_revalidation/e1_rare_seed{42,123,2026}/run_manifest.json` ve `data/preprocessor.pkl` / `data/clean_encoded_splits.npz`.
- Yeni readiness altyapısı: `configs/e3_clean_noniid_reference.yaml`, `src/clean_e3_runner.py`, `scripts/run_clean_e3.py`, `tests/test_clean_e3_runner.py`.
