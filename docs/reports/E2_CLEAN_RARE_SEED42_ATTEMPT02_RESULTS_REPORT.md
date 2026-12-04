# E2 Clean Rare-Class Seed 42 — Attempt 02 Sonuç Raporu

Tarih: 28 Ekim 2026. Deney kimliği: `E2_rare_class_clean_seed42_reference_attempt02`.

## 1. Tamamlanma durumu ve bu turda yapılan işlem

**Durum: COMPLETED — mevcut tamamlanmış koşu doğrulandı; yeniden çalıştırılmadı.**

İnceleme başında `results/clean_revalidation/e2_rare_seed42_attempt02/` dizini ve `COMPLETED` durumundaki manifest zaten mevcuttu. Kullanıcının “çıktı klasörü zaten varsa yeniden çalıştırma” koşulu uygulandı. Bu turda `--execute` komutu bir kez dahi çağrılmadı; yeni eğitim, kernel hesabı veya başka deney başlatılmadı. Var olan dizin runner tarafından reddedileceğinden yeni CLI dry-run da başlatılmadı. Bunun yerine kaynak CSV/NPZ doğrulayıcıları, kaydedilmiş preprocessing nesnelerinin yalnızca `transform` işlemi ve sonuçların salt okunur kontrolü kullanıldı.

Manifestin kayıtlı çalışma aralığı: **2026-10-28T14:20:33Z–2026-10-28T14:22:40Z**, Türkiye saatiyle **17:20:33–17:22:40**. Ölçülen runner süresi **126.380312 saniye**; bu süre bu turdaki dosya incelemesi değildir ve CLI preflight süresini içermez.

İki federatif alt manifest `completion_status=success`, `resumed_from=null` bildiriyor. Üç yöntemin sonuçları, on federatif validation confusion matrix'i ve CSV kayıtları mevcut. İncelemede çalışma başarısızlığına işaret eden bir tutarsızlık bulunmadı. **Seçilen 5. turun ayrı checkpoint dosyasının bulunmaması ve bazı zaman/istemci test ölçümlerinin kaydedilmemesi raporlama sınırlılığıdır**; eksik kayıtlar aşağıda NR olarak belirtilmiştir. NR = not reported / ayrı kaydedilmemiş.

Tekrar çalıştırılmayan, yetkilendirilmiş komut:

```powershell
.\.venv-py310\Scripts\python.exe scripts/run_clean_e2_pilot.py --config configs/e2_clean_rare_seed42_reference_v2.yaml --seed 42 --output results/clean_revalidation/e2_rare_seed42_attempt02 --execute
```

Bu komut artık mevcut sonuç dizininde yeniden kullanılmamalıdır.

## 2. Veri ve preprocessing doğrulaması

### 2.1. Salt okunur doğrulama sonuçları

| Kontrol | Sonuç | Kanıt |
| --- | --- | --- |
| Config / seed / protokol | PASS | V2, seed 42, rare_class_clean; config_snapshot.yaml içerik olarak V2 YAML ile aynı. |
| Ham özellik boyutları | PASS | 600×46 train; 1000×46 validation; 5000×46 test. |
| Kaynak CSV kimliği | PASS | Üç kaynak CSV'nin SHA-256 değerleri yeniden hesaplandı; temiz manifest ve koşu manifestiyle eşleşti. |
| Temiz NPZ ve E1 veri eşleşmesi | PASS | Dosya hash'leri, örnek fingerprint'leri, özellik sırası, sınıf sırası ve destekler doğrulandı. |
| Splitler arası içerik çakışması | PASS | Train–validation=0, train–test=0, validation–test=0; canonical feature identity kontrolü. |
| Split içi tekrar | PASS | Train=0, validation=0, test=0; doğrulayıcı tekrar veya etiket çatışmasında hata veriyor. |
| Preprocessing dosyası | PASS | E1/E2 SHA-256 tam eşleşti; açı aralığı [0, 3.14159265358979]. |
| Dönüştürülmüş diziler | PASS | Train 600×4, validation 1000×4, test 5000×4; E1/E2 bit düzeyinde aynı; maksimum fark 0; NaN/Inf yok. |
| Train-only fit | PASS — kod ve provenance | build_quantum_dataset yalnızca train üzerinde fit ediyor; validation/test transform ediliyor. |
| İstemci partition eşleşmesi | PASS | Seed 42 IID partition yeniden hesaplandı; 600 satır birer kez atandı; iki yöntemin veri fingerprint'i eşleşti. |
| Landmark / Nyström dönüşümü | PASS | Alt manifestler, ortak provenance ve 2./4. tur checkpoint dizilerinin hash'leri aynı. |
| Başlangıç durumu / ortak ayarlar | PASS | İlk round hash_before aynı; alt config'lerde yalnız aggregation farklı. |
| Tarihî cache / resume | PASS — kod ve kayıt | legacy_cache_used=false, resumed_from=null; E1 preprocessing yalnız referans kontrolü için okunuyor. |
| FAILED ve E1 arşivinin korunması | PASS | Önceki protected_before.json içindeki 26 dosyanın SHA-256, boyut ve mtime_ns değerleri değişmedi; ilk E2 hâlâ FAILED. |

Kontroller `src.clean_e1_runner.validate_clean_artifacts`, `src.clean_e2_runner.validate_e1_artifact_match` ve `_validate_partition` ile salt okunur yürütüldü; model veya preprocessing fit çağrılmadı. Çalışma anındaki kod fingerprint'i ile mevcut implementation fingerprint'i eşleşti; quantum_kernel.py SHA-256 da manifesttekiyle aynı. Partition ve dönüştürülmüş girdilerden yeniden oluşturulan federatif veri fingerprint'i:

`656f6d5156a072b578d9cd8885ba492ed75b4e281462c55289af93b2a75bb29d`

Bu doğrulama içerik ayrıklığını gösterir; kalıcı kaynak olay kimlikleri olmadığından fiziksel ağ olaylarının bağımsızlığını kanıtlamaz.

### 2.2. Kimlik kayıtları

| Öğe | SHA-256 |
| --- | --- |
| V2 config | `8d3d3f375f2d5ed58fa82e5470957881137c1ca9d3212f6d9d70e86da28ef040` |
| V1 config — değişmedi | `283e4f90112e2a3e5ce6be612b5a31339630e34d2aff6502d76427f75f034a55` |
| Temiz örnek manifesti | `974ea39c0640e9700eb15677a4fee2625258ff5231ee4fb7e5b47ef5c129db0f` |
| E1 koşu manifesti | `641d5e329ffa78657e2503efbdb7414f4607405e637a5fd6ce616e8f17fe005f` |
| train.npz | `3b6adc3338258001fb06beb9bfbae319d4cc04097de3b711a0b4977dcfe6bacb` |
| validation.npz | `d1518519627f0ed22aad28ce6b5204510ef0184b718bf89e212fc4ea49d18f44` |
| test.npz | `3c3b39575b187d05f4c3249c6898d3c0565f3062651091f50fda45739545db92` |
| Kaynak CSV train | `ede08dc57e57369fcf35a2b1ea81b81bad0a9a2ad91bc08eceb646bd89117b04` |
| Kaynak CSV validation | `b13775e87ef64c8dd66c910d4585323f99b1209f2508c75a0a0a8d584caf20d8` |
| Kaynak CSV test | `15aeb1f47a7bd3e3fc394d18d7b196b3640329abaae65d5220df4def6119bfc6` |
| E1/E2 preprocessing | `eeb9e61955c470e70157e6cb5c5920f3bbefe00c56da22c2f344e2fc2f4d1644` |
| Landmark | `1d85d5f96f74829a187826efacf11e5d250c7cab3cee78b3ad70e4e2db1e017a` |
| Nyström dönüşümü | `95224be3d07dff32a14fbee2286f08f976645112043bc01657b8c1f0ebcb9dd3` |

### 2.3. Protokol ve sınıf destekleri

Sınıf sırası bütün tablolarda ve confusion matrix'lerde **Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware** olarak sabittir.

| Sınıf | Train | Validation | Test |
| --- | --- | --- | --- |
| Benign | 10 | 20 | 100 |
| DDoS | 356 | 546 | 2825 |
| DoS | 64 | 94 | 501 |
| Mirai | 30 | 60 | 300 |
| Recon | 50 | 100 | 453 |
| Spoofing | 20 | 40 | 200 |
| Web | 50 | 100 | 433 |
| BruteForce | 10 | 20 | 100 |
| Malware | 10 | 20 | 88 |

Malware test desteği **88**, train desteği **10** olarak doğrulandı. Rare-class quota protokolü doğal kaynak dağılımı değildir.

| Parametre | Gerçekleşen değer |
| --- | --- |
| İstemci / katılım | 3; her turda 0, 1, 2 istemcileri |
| Partition | Sınıf-tabakalı IID; Dirichlet bölme kullanılmadı, alpha etkisiz. |
| Round / local epochs / optimizer | 5 / 3 / SGD; istemci başına turda 3 optimizer step, yöntem başına toplam 45 step |
| Learning rate / regularization | 0.20 / 0.20 |
| Federatif amaç | Crammer–Singer multiclass, yerel sınıf dengeli squared-hinge + regularization |
| Merkezi kontrol | Precomputed-kernel SVC; C=5, class_weight=balanced; yeni hiperparametre taraması yok. |
| Nyström | 16 synthetic landmark; seed 42; kernel_subsample=64 |
| Nyström sayısal parametreleri | ridge=1e-6; relative eigenvalue tolerance=1e-8; absolute tolerance=1e-10 |
| Preprocessing | centralized_legacy: train-fitted RobustScaler → PCA(4) → MinMaxScaler([0, 3.14159265358979]) |
| Kernel | Sabit 4-kübit fidelity feature map; quantum noise kapalı. |
| Privacy | locality; DP kapalı, secure aggregation yok. |
| Model seçimi | Validation fixed-9 Macro-F1; eşitlikte BA; tam eşitlikte önceki tur. |
| Ortam | Python 3.10.0; NumPy 2.2.6; scikit-learn 1.7.2; pandas 2.3.3; PennyLane 0.42.3; PyYAML 6.0.3. |

YAML'deki `kernel_type=iqp_zzfm` ve `n_layers=2` alanları runtime feature-map argümanı olarak aktarılmıyor; gerçekleşen sabit kernel kodu ve hash'i esas alındı. Parametrelerin yeni bir devre veya eğitilebilir kuantum model tanımladığı iddia edilmemektedir.

İstemci eğitim dağılımları:

| İstemci | N | Benign | DDoS | DoS | Mirai | Recon | Spoofing | Web | BruteForce | Malware |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 204 | 4 | 119 | 22 | 10 | 17 | 7 | 17 | 4 | 4 |
| 1 | 200 | 3 | 119 | 21 | 10 | 17 | 7 | 17 | 3 | 3 |
| 2 | 196 | 3 | 118 | 21 | 10 | 16 | 6 | 16 | 3 | 3 |

Her istemcinin 64 satırlık gradyan alt örneklemi tüm 9 sınıfı içeriyor; 5 tur × 3 istemci × 2 yöntem kayıtları kontrol edildi. Metadata eşiği nedeniyle `client_gradient_subsample_class_counts` kısa özetinde bazı düşük destekler saklanmıyor; tam `client_training_records.gradient_subsample_class_counts` bunları içeriyor. Bu durum sınıfın eğitimden düşürülmesi değildir.

## 3. Üç modelin test sonuçları

Bütün değerler 5000 satırlık aynı temiz test splitine aittir. Fixed-9 Macro-F1, dokuz sınıfın F1 ortalamasıdır; `zero_division=0`. BA gerçek desteği bulunan sınıfların Recall ortalamasıdır; burada dokuz sınıfın da desteği vardır.

| Yöntem | Accuracy | Balanced Accuracy | Fixed-9 Macro-F1 | Weighted-F1 |
| --- | --- | --- | --- | --- |
| Federatif Nyström — fed_sample | 0.133400 | 0.230625 | 0.094912 | 0.058357 |
| Federatif Nyström — fed_class_noise | 0.133200 | 0.230368 | 0.094484 | 0.058033 |
| Merkezi Nyström SVC | 0.155200 | 0.267171 | 0.146199 | 0.081357 |

Merkezi Weighted-F1 JSON'da ayrı alan olarak kaydedilmemiştir; **0.081357 değeri mevcut confusion matrix ve sınıf desteklerinden yeniden hesaplanmıştır**, yeni tahmin veya model değerlendirmesi değildir. Üç modelin test ve sınıf metrikleri confusion matrix'lerden tekrar hesaplandı; 127 sayısal alan kontrolü (JSON/CSV dahil) tolerans içinde geçti. Ayrıca on validation matrix'inden F1/BA yeniden hesaplandı ve round CSV'leriyle eşleştirildi.

JSON'daki `observed_class_macro_f1=0`, genel `benign_recall=0`, `memory_mb=0` gibi doldurulmamış dataclass alanları ölçüm olarak kullanılmadı. Benign Recall, doğrulanmış `per_class_recall_benign` ve confusion matrix'ten alındı.

## 4. Aggregation karşılaştırması

Testte `fed_sample − fed_class_noise`:

- Macro-F1: **+0.000427** (tam fark 0.0004273954368691768).
- Balanced Accuracy: **+0.000257**.
- Accuracy: **+0.000200**; doğru test tahmini sayısı 667 ve 666.

Bu koşuda sample-weighted yöntem çok az daha yüksek test sonucu verdi. Validation'da birleşik yöntemin daha yüksek olması testte üstünlüğe dönüşmedi. Tek seed ve bu küçük fark genel üstünlük veya istatistiksel anlamlılık kanıtı değildir.

Tur 1–5 boyunca sabit kalan ağırlıklar ve raporlanan kernel kalite değerleri:

| İstemci | N | fed_sample ağırlığı | fed_class_noise ağırlığı | Kernel kalite skoru |
| --- | --- | --- | --- | --- |
| 0 | 204 | 0.340000000 | 0.340006464 | 0.44 |
| 1 | 200 | 0.333333333 | 0.340831385 | 0.46 |
| 2 | 196 | 0.326666667 | 0.319162152 | 0.42 |

Ağırlık toplamı her turda 1 olarak doğrulandı. `fed_sample` yalnız örnek sayısını; `fed_class_noise` örnek sayısı × sınıf kapsaması^0.5 × yapısal kernel kalitesi^0.5 bileşimini normalize ediyor. Bu koşuda kuantum gürültüsü kapalıdır; kalite skoru gerçek donanım gürültü ölçümü değildir. Bu yöntem daha sonraki `fed_class_noise_aware` adlı ölçülen distortion tabanlı yöntemle karıştırılmamalıdır.

## 5. Validation checkpoint analizi

| Round | fed_sample Val F1 | fed_sample Val BA | fed_class_noise Val F1 | fed_class_noise Val BA |
| --- | --- | --- | --- | --- |
| 1 | 0.058552 | 0.180503 | 0.058552 | 0.180503 |
| 2 | 0.065851 | 0.196472 | 0.070772 | 0.199250 |
| 3 | 0.072555 | 0.204806 | 0.067655 | 0.202028 |
| 4 | 0.087539 | 0.213139 | 0.087539 | 0.213139 |
| 5 | 0.087671 | 0.213139 | 0.092186 | 0.215917 |

**İki yöntemde de seçilen tur 5.** Seçilen validation Macro-F1 değerleri sırasıyla **0.087671** ve **0.092186**. Sample-weighted validation F1 tur boyunca yükseliyor; birleşik yöntemde 3. turda geçici düşüş var. Seçim validation sonuçlarına göre F1 → BA → önceki tur kuralıyla yeniden doğrulandı.

Kodda best_validation_state final test değerlendirmesinden önce geri yükleniyor (`src/federation.py:2472–2486, 2543–2554`). Test girdileri istemci test shard'larında tutuluyor; eğitim güncellemesi veya checkpoint seçim ölçütü olarak kullanılmıyor. Merkezi SVC'nin C=5/balanced ayarı sabit; validation yalnız tanısal değerlendirme için kullanılmıştır (Val F1 **0.156470**, Val BA **0.281525**).

**Checkpoint kalıcılığı sınırlılığı:** Her iki alt klasörde yalnız `checkpoint_round_02.pkl` ve `checkpoint_round_04.pkl` vardır. Seçilen 5. tur bellekte test edilmiş, ayrı bir checkpoint olarak kaydedilmemiştir. Runner, YAML'deki checkpoint sıklığını fonksiyona aktarmadığı için fonksiyonun `checkpoint_every=2` varsayılanı geçerlidir. Kayıtlı sonuçlar 5. tur seçimiyle tutarlıdır; fakat seçilen modeli doğrudan dosyadan yeniden değerlendirme olanağı bu arşivde yoktur. Mevcut dosyalar değiştirilmedi ve checkpoint üretmek için yeniden eğitim yapılmadı.

İstemci başına kaydedilen Macro-F1:

| Round | Client 0 | Client 1 | Client 2 |
| --- | --- | --- | --- |
| 1 | 0.104575 | 0.132437 | 0.149552 |
| 2 | 0.105185 | 0.162864 | 0.223626 |
| 3 | 0.105185 | 0.162864 | 0.257392 |
| 4 | 0.108552 | 0.162864 | 0.257392 |
| 5 | 0.108552 | 0.152723 | 0.257392 |

Bu değerler iki yöntem için aynı; **son yerel gradyan eğitim alt örneklemindeki broadcast-model değerlendirmesidir**, bağımsız validation/test performansı değildir (`evaluate_broadcast_model`, `src/federation.py:1047`). Ayrı istemci test Precision/Recall/F1 kayıtları **NR**; global test confusion matrix'i istemci değerlendirme raporlarının toplamıdır.

## 6. Merkezi Nyström kontrolü

Merkezi Nyström SVC, aynı PCA dönüşümünü, 16 synthetic landmark'ı ve Nyström dönüşümünü kullanıyor. Merkezi referansa göre test farkları:

| Fark: federatif − merkezi Nyström | Macro-F1 | Balanced Accuracy | Accuracy |
| --- | --- | --- | --- |
| fed_sample | -0.051287 | -0.036546 | -0.021800 |
| fed_class_noise | -0.051714 | -0.036802 | -0.022000 |

Merkezi kontrol her iki federatif modelden daha yüksek Macro-F1/BA sağlıyor. Bununla birlikte precomputed-kernel merkezi SVC ve federatif Crammer–Singer SGD aynı optimizasyon hedefi, sınıf ağırlığı uygulaması veya çözüm prosedürünü paylaşmaz. Federatif model sınırlı tur/yerel adım ve alt örneklem kullanır. **Bu fark yalnızca federasyonun nedensel etkisi olarak yorumlanamaz.**

## 7. E1 Clean Seed 42 ile sınırlı karşılaştırma

Kaynak: `results/clean_revalidation/e1_rare_seed42/E1/validation_selected_results.json`. E1/E2 ham splitler ve preprocessing eşleşiyor; E1 tam fidelity kernel kullanırken E2 Nyström rank-16 yaklaşımı kullanıyor.

| E1 referansı | C | Class weight | Accuracy | BA | Test Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| fixed_E1_C5_balanced | 5 | balanced | 0.137200 | 0.276329 | 0.125455 |
| validation_selected | 50 | none | 0.651800 | 0.238783 | 0.209496 |

Sabit C=5/balanced E1 QKSVM'ye göre:

| E2 yöntemi − sabit E1 QKSVM | Macro-F1 farkı | BA farkı |
| --- | --- | --- |
| fed_sample | -0.030544 | -0.045704 |
| fed_class_noise | -0.030971 | -0.045960 |
| central_nystrom_svc | +0.020743 | -0.009158 |

Merkezi Nyström'nün Macro-F1'i tam-kernel sabit QKSVM'den yüksekken BA'sı biraz düşüktür; yaklaşımın her metrikte monoton kayıp verdiği ileri sürülemez. Validation-selected E1 QKSVM farklı C/class_weight seçimi kullandığından sabit-parametre karşılaştırmasından ayrı gösterilmiştir. E2 için yeni hiperparametre taraması yapılmadı. Hiçbir sonuç kuantum avantajı kanıtı değildir.

## 8. Sınıf bazlı sonuçlar ve nadir saldırılar

Aşağıdaki değerler test Precision/Recall/F1'dir; destekler Bölüm 2.3'te verilmiştir.

| Yöntem | Sınıf | Support | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| fed_sample | Benign | 100 | 0.081967 | 0.400000 | 0.136054 |
| fed_sample | DDoS | 2825 | 0.230769 | 0.005310 | 0.010381 |
| fed_sample | DoS | 501 | 0.138803 | 0.986028 | 0.243350 |
| fed_sample | Mirai | 300 | 0.206349 | 0.086667 | 0.122066 |
| fed_sample | Recon | 453 | 0.186441 | 0.024283 | 0.042969 |
| fed_sample | Spoofing | 200 | 0.166667 | 0.015000 | 0.027523 |
| fed_sample | Web | 433 | 0.414286 | 0.066975 | 0.115308 |
| fed_sample | BruteForce | 100 | 0.079734 | 0.480000 | 0.136752 |
| fed_sample | Malware | 88 | 0.076923 | 0.011364 | 0.019802 |
| fed_class_noise | Benign | 100 | 0.081633 | 0.400000 | 0.135593 |
| fed_class_noise | DDoS | 2825 | 0.234375 | 0.005310 | 0.010384 |
| fed_class_noise | DoS | 501 | 0.138725 | 0.986028 | 0.243230 |
| fed_class_noise | Mirai | 300 | 0.208000 | 0.086667 | 0.122353 |
| fed_class_noise | Recon | 453 | 0.186441 | 0.024283 | 0.042969 |
| fed_class_noise | Spoofing | 200 | 0.166667 | 0.015000 | 0.027523 |
| fed_class_noise | Web | 433 | 0.405797 | 0.064665 | 0.111554 |
| fed_class_noise | BruteForce | 100 | 0.079734 | 0.480000 | 0.136752 |
| fed_class_noise | Malware | 88 | 0.083333 | 0.011364 | 0.020000 |
| central_nystrom_svc | Benign | 100 | 0.314516 | 0.390000 | 0.348214 |
| central_nystrom_svc | DDoS | 2825 | 0.590909 | 0.004602 | 0.009132 |
| central_nystrom_svc | DoS | 501 | 0.136500 | 0.998004 | 0.240154 |
| central_nystrom_svc | Mirai | 300 | 0.000000 | 0.000000 | 0.000000 |
| central_nystrom_svc | Recon | 453 | 0.339286 | 0.083885 | 0.134513 |
| central_nystrom_svc | Spoofing | 200 | 0.363636 | 0.020000 | 0.037915 |
| central_nystrom_svc | Web | 433 | 0.356083 | 0.277136 | 0.311688 |
| central_nystrom_svc | BruteForce | 100 | 0.084906 | 0.540000 | 0.146739 |
| central_nystrom_svc | Malware | 88 | 0.084211 | 0.090909 | 0.087432 |

- Benign: federatif iki yöntem 40/100, merkezi Nyström 39/100 doğru tespit ediyor.
- Web: fed_sample 29/433, fed_class_noise 28/433, merkezi Nyström 120/433.
- BruteForce: federatif yöntemler 48/100, merkezi 54/100.
- Malware: iki federatif yöntem 1/88, merkezi 8/88. Eğitimde yalnız 10 Malware örneği bulunuyor.
- DoS Recall yüksek (federatif 494/501, merkezi 500/501), ancak DoS F1 yaklaşık 0.24. Diğer sınıfların DoS olarak tahmin edilmesi bu Recall'ı tek başına başarı göstergesi yapmaz.
- Mirai: federatif modeller 26/300, merkezi model 0/300; DDoS ise 15/2825 ve 13/2825 doğru tespitle çok zayıftır.

DoS tahmini sayıları sırasıyla **3559, 3561 ve 3663**. Modellerin güçlü DoS yönelimi, yüksek DoS Recall ile genel düşük Macro-F1'in birlikte görülmesini açıklayan gözlemdir; nedenine ilişkin kontrollü nedensel deney yapılmadı. Düşük nadir sınıf eğitim desteği ve tek seed nedeniyle genelleme sınırlıdır.

### Test confusion matrix'leri

Satırlar gerçek, sütunlar tahmin sınıfıdır. Sıra: Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware.

**Federatif Nyström — fed_sample**

```text
  40    7    2    4    7    7    5   28    0
   1   15 2753   46    0    0    0    6    4
   0    0  494    7    0    0    0    0    0
   0    0  269   26    0    0    0    2    3
 151   28   35   36   11    3   16  171    2
  62   12    5    4   24    3    6   84    0
 156    3    1    2   14    5   29  220    3
  39    0    0    1    3    0    9   48    0
  39    0    0    0    0    0    5   43    1
```

**Federatif Nyström — fed_class_noise**

```text
  40    6    3    4    7    7    5   28    0
   1   15 2754   45    0    0    0    6    4
   0    0  494    7    0    0    0    0    0
   0    0  269   26    0    0    0    2    3
 151   28   35   36   11    3   16  171    2
  62   12    5    4   24    3    6   84    0
 158    3    1    2   14    5   28  220    2
  39    0    0    1    3    0    9   48    0
  39    0    0    0    0    0    5   43    1
```

**Merkezi Nyström SVC**

```text
  39    1    4    0    9    2   11   33    1
   0   13 2782    0   18    1    0    2    9
   0    1  500    0    0    0    0    0    0
   0    1  294    0    0    0    0    2    3
  24    3   76    0   38    0  106  177   29
  33    3    5    0   20    4   43   87    5
  21    0    2    0   13    4  120  235   38
   2    0    0    0   12    0   30   54    2
   5    0    0    0    2    0   27   46    8
```

## 9. Hesaplama ve iletişim maliyetleri

### 9.1. Zamanlar

| Ölçüm (saniye) | fed_sample | fed_class_noise | Merkezi Nyström SVC |
| --- | --- | --- | --- |
| Toplam yöntem süresi | 38.771233 | 42.068477 | NR |
| Tur süreleri toplamı; validation dahil | 7.538533 | 9.704417 | Uygulanamaz |
| İstemci yerel eğitim süreleri toplamı | 1.852559 | 2.886971 | Uygulanamaz |
| SVC fit süresi | Uygulanamaz | Uygulanamaz | 0.011153 |
| Train cross-kernel süresi | Yerel sürelerin içinde | Yerel sürelerin içinde | 2.547799 |
| Validation cross-kernel süresi | İlk tur süresinin içinde | İlk tur süresinin içinde | 3.541095 |
| Test cross-kernel süresi | 31.100653 | 32.214183 | 33.650635 |
| Test skor/loss hesaplama; kernel hariç | 0.006025 | 0.005026 | NR |
| Tam test aşaması ayrı duvar süresi | NR | NR | NR |

Runner toplamı **126.380312 saniye**. `train_time_sec` alanı gerçekte round sürelerinin toplamıdır; validation hesaplamasını da içerir. Yerel eğitim süreleri feature/kernel hazırlığını içerebilir; tabloda verilen iç içe zamanları toplayıp yeni bir toplam süre türetilmemiştir. Test kernel zamanı ayrı tutulmuştur; yalnız küçük `inference_time_sec` değerini tüm test maliyeti olarak sunmak yanlıştır. Merkezi modelin tam yöntem/test duvar süresi ayrı ölçülmediğinden tahmin edilmedi.

| Round | fed_sample süre (s) | fed_class_noise süre (s) |
| --- | --- | --- |
| 1 | 7.272729 | 9.473173 |
| 2 | 0.066989 | 0.063181 |
| 3 | 0.075043 | 0.047281 |
| 4 | 0.060454 | 0.051779 |
| 5 | 0.063318 | 0.069002 |

| İstemci | fed_sample yerel toplam (s) | fed_class_noise yerel toplam (s) | Her yöntemde optimizer step |
| --- | --- | --- | --- |
| 0 | 0.659571 | 0.955685 | 15 |
| 1 | 0.594677 | 0.931684 | 15 |
| 2 | 0.598310 | 0.999602 | 15 |

### 9.2. İletişim muhasebesi

İki yöntem için aynı hesaplanan byte değerleri:

| Kapsam | Upload (byte) | Download (byte) | Toplam (byte) |
| --- | --- | --- | --- |
| Her round; eğitim ve değerlendirme mesajları | 7455 | 12363 | 19818 |
| 5 round | 37275 | 61815 | 99090 |
| Final test raporları ek upload | 2556 | 0 | 2556 |
| Yöntem başına genel toplam | 39831 | 61815 | 101646 |

Final test raporu farkı, kaydedilen toplam upload ile round upload toplamı arasından **türetilmiştir**. `evaluation_report_upload_bytes=0` varsayılan alanı gerçek toplam rapor trafiği olarak kullanılmamıştır. Merkezi SVC için federatif iletişim uygulanamaz. Bunlar Python mesaj serileştirme/payload muhasebesidir; ağ protokolü overhead'i, bağlantı kurulumu, paket kaybı veya gerçek ağ gecikmesi ölçümü değildir.

## 10. Bilimsel sınırlamalar ve kayıt kapsamı

1. Tek seed, 600 train ve rare-class kota protokolü: genel üstünlük, istatistiksel anlamlılık veya doğal trafik prevalansına genelleme yapılamaz.
2. İki federatif yöntemin partition, özellik dönüşümü, landmark, initialization ve optimizasyon ayarları eşleşmiştir; bu eşleştirilmiş tek koşuda aggregation farkı küçüktür.
3. Merkezi SVC–federatif SGD optimizasyon ve örnek kullanım farkları vardır; kayıp yalnız federasyona bağlanamaz. E1 tam kernel ve E2 Nyström ayrımı da korunmalıdır.
4. `locality` tek süreçli istemci-yerel değerlendirme simülasyonudur. Merkezi train preprocessing kullanılmıştır; süreç/bellek izolasyonu, uçtan uca DP veya secure aggregation garantisi yoktur.
5. Gürültü kapalıdır. `fed_class_noise` ismi gerçek noisy-device deneyi anlamına gelmez; alt manifestteki genel noise-model açıklaması bu koşuda etkin bir kanal olduğunun kanıtı değildir.
6. İçerik hash ayrıklığı doğrulanmıştır; kalıcı event ID olmadığı için kaynak olay bağımsızlığı kanıtlanamaz.
7. Seçilen 5. tur ve merkezi SVC model nesnesi ayrı kalıcı model dosyaları olarak arşivlenmemiştir; salt sonuçlardan aynı model tekrar çağrılamaz. Sonuç hesaplaması tamamlanmış olmakla model-artifact teslimi aynı şey değildir.
8. İstemci test metrikleri ayrı tutulmamış; yerel eğitim alt örneklem skorları held-out sonuç yerine kullanılamaz. Tam test duvar süreleri ve peak memory ayrıca raporlanmamıştır.
9. Tam satır bazlı test tahmin dosyası yoktur; burada doğrulama toplulaştırılmış confusion matrix ve mevcut kod/manifest düzeyindedir. Yeni tahmin/model eğitimi üretilmedi.
10. JSON bazı varsayılan alanları ve DP kapalı durumu için `Infinity` içerir; bunlar ayrı bilimsel ölçüm veya formal gizlilik bütçesi kabul edilmedi.

### Dosya kaynakları ve koruma

Ana sonuç kaynakları:
- `results/clean_revalidation/e2_rare_seed42_attempt02/run_manifest.json`
- `results/clean_revalidation/e2_rare_seed42_attempt02/results.json`
- `results/clean_revalidation/e2_rare_seed42_attempt02/config_snapshot.yaml`
- İki yöntem altındaki `test_metrics.json`, `raw_results.csv`, `round_metrics.csv`, `experiment_manifest.json`.
- `data/preprocessor.pkl`, `data/dataset_stats.json`, `data/label_mapping.json`, üç `class_distribution_*.csv`.
- Her yöntemde `checkpoint_round_02.pkl`, `checkpoint_round_04.pkl`.
- `results/clean_revalidation/e1_rare_seed42/run_manifest.json`, `data/preprocessor.pkl`, `E1/validation_selected_results.json`.
- `results/clean_data_validation/rare_class/seed_42/{train,validation,test}.npz` ve `manifest.json`.
- Önceki koruma kanıtı: `results/clean_revalidation/e2_preprocessing_identity_check/protected_before.json`.

Kaynak kod bağlantıları: `src/clean_e2_runner.py:440–671` (execute, eşleşme ve sonuçlar), `src/data_pipeline.py:1047–1064` (train-only fit), `src/federation.py:1047–1062` (istemci train-altörneklem skorları), `src/federation.py:2472–2554` (validation seçimi/test), `src/federation.py:2592` (süre alanı).

Attempt02 klasöründeki mevcut **21 dosya** salt okunur kullanıldı. Bu turda yalnız bu yeni rapor oluşturuldu; mevcut deney sonuçları, FAILED arşivi, clean artifact'ler, kodlar ve akademik makale düzenlenmedi. Önceki 28 odaklı/214 regresyon testi bilgileri readiness çalışmasına aittir; bu turda test paketi yeniden çalıştırılmadı. Bu raporun sayısal kontrolleri model eğitimi içermeyen dosya doğrulamalarıdır.

## 11. Sonuç ve sonraki aşama önerisi

**E2 Clean Rare-Class Seed 42 Attempt 02'nin mevcut tamamlanmış sonuçları doğrulandı.** `fed_sample` test Macro-F1 bakımından 0.000427 daha yüksek; merkezi Nyström SVC iki federatif modelin üzerindedir. Nadir sınıf tespiti, özellikle Malware ve Web'de federatif modeller için zayıftır; yüksek DoS Recall genel başarı anlamına gelmez.

Bu sonuçlar tek seed'lik kontrollü bulgudur. Başka seed ile devam edilmesi ancak ayrı kullanıcı onayıyla ele alınmalıdır; seçilen-model dosyası kalıcılığı ve raporlanan süre kapsamları o kararda dikkate alınabilir. **Bu aşamada başka seed/protokol/deney başlatılmadı; çalışma burada durduruldu.**

