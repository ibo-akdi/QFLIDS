# QFL_IDS — E6 Clean Readout Protocol Freeze and Technical Audit

**Audit type:** Salt okunur kaynak/provenance incelemesi  
**Deney durumu:** E6 clean koşusu başlatılmadı; kernel, Nyström landmark veya model hesaplanmadı.  
**Karar:** Bilimsel protokol FROZEN; uygulama NOT READY.

## 1. RQ4 kapsamı

Makaledeki RQ4, ölçüm readout bit-flip’lerinin kernel ve sınıflandırma sonuçlarına etkisini soruyor (PAPER/QFL_IDS_SUBMISSION_FINAL.md, §1.6, §3.8, §5.6/Table 14 ve §7.5). Bu raporda dondurulan clean çalışma, sabit dört kübitli fidelity kernel üzerinde analitik, bağımsız ve simetrik measurement-readout bit-flip olasılığı p değiştiğinde Nyström gösterimi ve merkezi çok sınıflı IDS performansının nasıl değiştiğini inceler.

Bu kapsam yalnızca yazılım simülasyonundaki ölçüm çıkışı kanalına ilişkindir. Kapı depolarizing noise, finite-shot örnekleme, donanım kalibrasyonu veya fiziksel QPU deneyi değildir. E5’in istemci model-update katsayı/bias vektörüne eklediği Gaussian gürültüden; ayrıca extended validation’daki devre içi depolarizing koşullarından farklıdır. Makaledeki “hardware robustness”, gerçek NISQ cihazında doğrulama veya genel gate-noise dayanıklılığı şeklinde yorumlanmamalıdır. RQ4 clean sonuç olarak korunabilir, ancak bu sınırlarla ifade edilmelidir.

## 2. Gerçek tarihî readout mekanizması

İncelenen kaynaklar: scripts/run_e6_nystrom_noise_multiseed.py:21–31, 110–143, 145–169; src/e6_nystrom.py:124–157; tests/test_e6_nystrom_protocol.py.

Kaynak kod, dört ölçüm bitinin ideal overlap devresinden gelen 16 elemanlı çıktı olasılık dağılımını analitik olarak ağırlıklandırıyor. z ölçüm bit dizisi ve |z| Hamming ağırlığı olmak üzere kullanılan all-zero gözlem olasılığı:

    K_p(x,y) = Σ_z P(z|x,y) p^|z| (1-p)^(4-|z|)

Bu, hesaplanmış kernel matrisine sonradan rastgele perturbation eklemek değildir. Dört bit üzerinde bağımsız ve simetrik bit-flip kanalının olasılığını ideal ölçüm dağılımına uygular. Kodun p doğrulaması [0,1] aralığını kabul eder. p=0’da yalnız all-zero ölçüm sonucu ağırlık alır ve ideal fidelity kernel’in all-zero olasılığı elde edilir; p=0.1 aynı analitik likelihood ile hesaplanır. Shot sampling kullanılmaz: tarihî runner NISQNoiseConfig içinde n_shots=0 kurar ve bu E6 yolunda binomial shot çekilişi yapılmaz. Böylece “analitik” burada sonlu-shot gürültüsü eklenmeden olasılık dağılımından hesaplama anlamındadır.

Kaynakta forward ve reverse overlap outcome dağılımları hesaplanıp ortalanır; Kmm ayrıca simetrikleştirilir. Tarihî E6 runner’ında gate depolarizing, phase damping veya amplitude damping oranları sıfırdır. Genel quantum-kernel modülünün başka devre gürültüsü imkânları bu E6 koşusunun parçası değildir. Test dosyası dense devre outcome’larının PennyLane ideal devresiyle eşleşmesini ve sabit landmark Nyström özelliklerini doğruluyor; ancak p=0/p=0.1 readout likelihood formülü için doğrudan birim testi görünmüyor. Bu, ileride yazılacak clean E6 test planında kapatılması gereken kapsama boşluğudur; bu görevde test çalıştırılmamıştır.

## 3. Tarihî E6 protokolü ve clean ile sınırı

Tarihî runner’daki sabitler: seed 42, 123, 2026; p={0, 0.001, 0.01, 0.05, 0.1}; C adayları {0.1, 1, 5, 10}; landmark adedi 16. Tarihî veri kaynağı eski E4 multiseed arşividir ve fixed_splits_and_map.npz içindeki split/map artifact’lerini kullanır. Bu kayıtlar clean E1 NPZ’leri değildir; tarihî metrikler clean E6 sonucu veya clean performans eşiği olarak kullanılamaz.

Tarihî uygulama her p için aynı seed’in split ve landmark’larını tutar; readout seviyesi değiştikçe Kmm, Knm, özellik dönüşümü ve model değişebilir. Outcome dağılımları p seviyeleri arasında amorti edilir. Dört C adayı her p için train’de fit edilip validation’da karşılaştırılır; seçilen C ile estimator tekrar train edilir ve yalnız sonra test edilir. Kaynakta C seçimi validation Macro-F1, eşitlikte daha küçük C’dir: max(validation_macro_f1, −C). E1 clean model aramasındaki tie-break ise Macro-F1, sonra Balanced Accuracy, sonra daha küçük C’dir. E6 için tarihî readout protokolüne sadık kalmak üzere bu rapor Macro-F1 ardından küçük C kuralını dondurur; E1 seçme kuralını E6’ya sessizce taşımayıp farkını kayda geçirir.

Tarihî test confusion matrix ve sınıf raporu sabit dokuz etiketi kullanır. Macro-F1 çağrısı açık labels argümanı vermese de Rare-Class tarihî testinde dokuz sınıfın gerçek desteği vardır. Clean runner, metrik tanımını belirsizlikten arındırmak için labels=0..8 ve zero_division=0 ile Fixed-9 Macro-F1’i açıkça hesaplamalıdır.

## 4. Dondurulmuş clean veri ve provenance protokolü

Clean veri yalnız CICIoT2023 Rare-Class protokolüdür: her seed için 600 train, 1.000 validation, 5.000 test; 46 ham özellikten train-only preprocessing ile dört model özelliği; dokuz sabit sınıf. Clean E1 rare artifact manifestleri kaynak CSV fingerprint’lerini ve split ayrıklığını kaydeder. Audit sırasında mevcut NPZ dosyalarının SHA-256 değerleri manifest artifact hash’leriyle eşleşti; her üç rare manifest de splitler arası overlap değerini sıfır bildiriyor. Clean artifact’ler değiştirilmedi.

| Seed | Clean manifest SHA-256 | Train NPZ SHA-256 | Validation NPZ SHA-256 | Test NPZ SHA-256 | E1 preprocessing SHA-256 |
|---:|---|---|---|---|---|
| 42 | 974ea39c0640e9700eb15677a4fee2625258ff5231ee4fb7e5b47ef5c129db0f | 3b6adc3338258001fb06beb9bfbae319d4cc04097de3b711a0b4977dcfe6bacb | d1518519627f0ed22aad28ce6b5204510ef0184b718bf89e212fc4ea49d18f44 | 3c3b39575b187d05f4c3249c6898d3c0565f3062651091f50fda45739545db92 | eeb9e61955c470e70157e6cb5c5920f3bbefe00c56da22c2f344e2fc2f4d1644 |
| 123 | ea163e7353ba13abc5d1ee486baa19b445c9ea580660474c9cc2013e954dc29d | 91bfaccc58a5f8f01ec59f088ab3e76078dfc97b11a3af211d4a7eec54677661 | 20da08e5513943b558695f7477dcc27b721ad3e33eb1277e275cb6450759662e | 1293b6abb5ccd9e15afa86adf9da9f7c02d3a941b2a4ab6fac9480453a34ae44 | fe9b5ee655c075f4c60dc7c6e3bbceabee59f27de1d7364694483cbeaf14b6d6 |
| 2026 | ad842c3da5c30dff133cfca16321bae97227bf296c0ab43a22c723f3fd034778 | b7c2f9682adc6830dfae001db9483c356febe9786fcf2c9a2a6f75047c8cfa62 | 96857f8ad72c52712c7417116d727105b1a1622b95b4c98b54b1416f56602a2d | f4ec10c7929df5597e779505e1fe78d3393e2af7a7e1bae0fdbf122fb6d09046 | db9ce7b6f2cb06526cd952855a75e8ef986788c800f5bdda4cab63d63bb713d6 |

Kaynak split fingerprint’leri üç seed’de aynıdır: train ede08dc57e57369fcf35a2b1ea81b81bad0a9a2ad91bc08eceb646bd89117b04; validation b13775e87ef64c8dd66c910d4585323f99b1209f2508c75a0a0a8d584caf20d8; test 15aeb1f47a7bd3e3fc394d18d7b196b3640329abaae65d5220df4def6119bfc6. E1 preprocessing RobustScaler, PCA(4) ve MinMaxScaler açı dönüşümünü yalnız train’de fit eder; validation/test yalnız transform edilir. E6 clean uygulaması her seed’de ilgili E1 artifact/preprocessing kimliğini doğrulamalı; sınıf sırası Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware olmalıdır. Test, preprocessing fit’i, landmark belirleme, diagnostik eşik seçimi veya C seçimine girmemelidir.

Üç seed aynı kaynak veri havuzundan örneklenmiştir; bağımsız veri kümeleri değildir. Kaynak olay kimlikleri doğrulanmadığından aynı satır/özellik örüntülerinin fiziksel olarak bağımsız ağ olayları olduğunu ileri sürmek mümkün değildir. Rare-Class quota dağılımı doğal saldırı prevalansı değildir.

## 5. E1 clean referans değerleri ve tutarlılık notu

E1 referansları sonuç raporlarıyla ilgili clean E1 raw results/manifest kayıtlarından çaprazlandı. Fixed-model C=5, balanced ayarları ile validation-selected tabloları birbirinden ayrıdır. E6 p=0 kontrolü E6’nın kendi clean sample, kernel, landmark ve Nyström protokolüyle üretilmelidir; aşağıdaki E1 sayılarını p=0 sonucu olarak yeniden kullanmak doğru değildir.

| Protokol / seed | Fixed QKSVM Fixed-9 Macro-F1 | Fixed PCA4 RBF-SVM Fixed-9 Macro-F1 | Açıklama |
|---|---:|---:|---|
| Rare, 42 | 0.1255 | 0.1404 | E1 fixed C=5, balanced |
| Rare, 123 | 0.2404 | 0.1869 | E1 fixed C=5, balanced |
| Rare, 2026 | 0.2312 | 0.1331 | E1 fixed C=5, balanced |
| Natural, 42 | 0.1550 | 0.1731 | Fixed-9; Natural ayrı sampling protokolü |

E6_E9_CLEAN_SCIENTIFIC_PRIORITY_AND_SCOPE_REPORT.md içinde Natural E1 için QKSVM 0.1541 ve PCA4 RBF-SVM 0.1673 yazılmıştır. Bunlar authoritative clean E1 Natural sonuç raporuyla uyuşmuyor. Natural sonuç raporu ve E1 result CSV’deki fixed-nine tanımına göre QKSVM 0.1550416, PCA4 RBF-SVM yaklaşık 0.1731’dir. Natural testte Malware desteği sıfır olduğu için fixed-nine Macro-F1 sıfır destekli sınıfa zero_division=0 uygular; Balanced Accuracy ise pozitif gerçek desteği olan sekiz sınıf üzerinde hesaplanır. Bu Natural sayılarını Rare-Class üç-seed sonuçlarıyla birleştirmeyin. Önceki kapsam raporu değiştirilmemiştir; bu tutarsızlık bu raporda kayda geçirilmiştir.

## 6. Dondurulan p grid’i ve deney birimi

| Condition | Measurement-readout bit-flip probability |
|---|---:|
| p_0 | 0 |
| p_0.001 | 0.001 |
| p_0.01 | 0.01 |
| p_0.05 | 0.05 |
| p_0.1 | 0.1 |

Seeds 42, 123, 2026 ile toplam 3 × 5 = 15 raporlanabilir clean koşul vardır. Aynı seed’in beş kolunda train/validation/test örnek kimliği, E1 preprocessing, ideal devre ve kernel config, sentetik landmark koordinatları, model ailesi, sınıf sırası ve metrikler sabit tutulur. Kontrolsüz başka müdahale eklenmez.

## 7. Landmark ve p-specific Nyström politikası

Her seed için bir kez üretilmiş aynı 16 sentetik landmark koordinatı beş p kolunun hepsinde kullanılmalı; landmark üretim kuralı, seed, koordinat şekli ve hash kaydedilmelidir. Landmark’lar test örneklerinden seçilmemeli ve tarihî E6 map/landmark arşivi clean koşuya taşınmamalıdır. İleri uygulamada mevcut proje sentetik landmark üretim kuralını koddan açıkça yeniden kullanıp provenance’ını sabitlemelidir; bu rapor yeni generator tanımlamaz.

p değişince kernel likelihood’ı değiştiği için Kmm, Knm ve Nyström whitening/feature transform’unun değişmesi beklenir. Her p için ayrı kernel matrix/map provenance ve ayrı transform hash’i kaydedilmelidir. Aynı seed içindeki ham landmark hash’i sabit olmalı; farklı p transform hash’lerinin eşitliği beklenmemelidir. Cache anahtarı en az clean artifact SHA, seed, preprocessing/feature identity, devre ve kernel config, landmark hash, p, kernel implementation/version ve eigenvalue stabilization politikasını içermelidir. Tarihî cache veya p’siz/seed’siz map cache kullanılmamalıdır.

## 8. Kernel sayısal kararlılığı ve diagnostikler

Tarihî uygulama iki yönlü kernel değerlendirmesini ortalar, Kmm’yi simetrikleştirir ve eşiğin altındaki pozitif özdeğerleri Nyström whitening’den çıkarır. Eşik mutlak 1e-10 veya göreli 1e-8 × max(λmax,0) değerlerinin büyüğüdür. Hiç pozitif retained eigenvalue kalmazsa çalışma hata verir. Bu kural clean protokol için de önceden sabitlenir; sonuçlara bakarak eşik değiştirilemez.

Her p’de kaydedilecek diagnostikler: forward/reverse farkı, simetrikleştirme sonrası Kmm symmetry error, Kmm diagonal aralığı, tam özdeğer min/max ve negatif özdeğer sayısı, eşik, retained/discarded rank ve retained spektrum condition number (tanımlıysa); train Gram symmetry/eigenvalue/negative count/effective rank; finite check; model feature dimension; p=0 train-kernel’e benzerlik; sabit 64 train-row diagnostik altkümesindeki göreli Frobenius Nyström approximation error. Aynı seeded train-only altkümesi tüm p’lerde kullanılmalıdır.

Symmetrization ve küçük özdeğer kesimi sayısal olarak tanımlı bir dönüşüm sağlar; gürültülü tam kernel’in PSD olduğunu kanıtlamaz. Feature Gram’ının F Fᵀ biçimiyle PSD çıkması da kullanılan yaklaşık feature uzayının cebirsel sonucudur, ham readout kernel’inin PSD garantisi değildir. Negatif özdeğerler, rank düşmesi, kötü koşul sayısı veya yüksek approximation error sonuç olarak raporlanmalı; sessizce gizlenmemeli ya da eşik sonradan ayarlanmamalıdır. Approximation error düşüşü tek başına sınıflandırma performansının yükseldiğini göstermez.

## 9. SVC seçimi ve adil karşılaştırma

Model ailesi centralized SVC on Nyström quantum-kernel features’tır. C adayları 0.1, 1, 5, 10; class_weight balanced; karar fonksiyonu one-vs-rest ve random_state seed’e bağlıdır. Her seed-p kolunda dört aday yalnız train’de fit edilir; validation’da Fixed-9 Macro-F1 (labels 0..8, zero_division=0) ile seçilir; eşitlikte daha küçük C tercih edilir. Seçilen C kilitlenip son model train’de fit edilir; test yalnız seçim bittikten sonra bir kez değerlendirilir. Validation Balanced Accuracy ayrıca raporlanır, fakat tarihî E6 seçim kuralına ek tie-break değildir.

Her p’de C’nin yeniden seçilmesi validation-controlled bir prosedürdür. Dolayısıyla p’ler arasındaki nihai test farkı yalnız sabit C altında readout değişimini değil, validation’ın p’ye verdiği C seçim tepkisini de içerir. Rapor, seçilen C’yi ve validation metriklerini her koşulda göstererek bu etkiyi görünür kılmalıdır. Salt kernel-noise etkisi için ayrı sabit-C analiz ancak önceden kayıtlı ikincil betimleyici analiz olarak sunulabilir; test sonuçlarına bakarak C grid’i veya tie-break değiştirilemez.

15 seed-p kolu × 4 aday = 60 candidate SVC fit’i gerekir. Tarihî kod seçilen modeli ayrıca yeniden fit ettiğinden, aynı yürütme biçimi sürdürülürse toplam fit çağrısı 75 olabilir. Bu görevin hiçbir fit’i çalıştırmadığı özellikle belirtilir. Tarihî test metrikleri veya E1/E2/E5 skorları clean p=0 baseline yerine geçmez.

## 10. Metrikler, leakage kontrolü ve kabul ölçütleri

Birincil metrik Fixed-9 Macro-F1; ikincil metrik Balanced Accuracy’dir. Ek olarak accuracy, weighted-F1, her sınıf için support/precision/recall/F1, confusion matrix, selected C, validation Macro-F1 ve BA, kernel/map diagnostikleri, runtime, ölçülebiliyorsa peak RSS ve güvenilir biçimde instrument edilebiliyorsa kernel evaluation count kaydedilir. Confusion matrix’ten yeniden hesaplanan metriklerle rapor JSON değerleri karşılaştırılır. Dokuz sınıf sırası bütün koşullarda sabittir.

Approximation diagnostikleri yalnız train’den önceden sabitlenmiş 64 satırlık altkümede yapılır. Test verisi landmark seçimine, preprocessing fit’ine, kernel stabilization parametresi seçimine veya C seçimine girmez. Validation yalnız dondurulmuş C grid’inde model seçer; test, seçilen classifier kilitlendikten sonra final değerlendirmedir. Aynı seed içinde p dışında karşılaştırmayı etkileyen ayarların hash/provenance eşleşmesi PASS kriteridir.

Gelecek clean E6 PASS kapıları: E1 clean manifest/NPZ hash doğrulaması; split overlap sıfır; train-only preprocessing; same-seed shared landmarks; readout p’nin doğru analitik kanala uygulanması; historical cache engeli; kernel finiteness/symmetry/eigen diagnostics; rank/approximation error kaydı; validation-only C seçimi; test-after-selection; Fixed-9 metrik ve confusion consistency; model-state ve kernel/map provenance; output fail-closed/overwrite yasağı; historical/clean sonuç ayrımı. Yüksek Macro-F1 teknik başarı şartı değildir. Kernel diagnostikleri başarısızsa çalışma başarısız/kararsız olarak raporlanır, parametreler otomatik ayarlanmaz.

## 11. Cache, output ve model provenance

Önerilen bağımsız output yolu: results/clean_revalidation/e6_rare_seed{seed}_readout_{condition}/. Her seed-p koşulu ayrı output olmalı; var olan klasör reddedilmeli, resume veya overwrite olmamalıdır. Mevcut E6 tarihî runner sabit tarihî SOURCE_ROOT ve tek OUT yapısına sahiptir; clean E6 allowlist/seed-p-output güvenliği mevcut kaynakta doğrulanmış değildir. Bu nedenle doğrudan tarihî runner’ı çalıştırmak uygun değildir.

E6 merkezi SVC olduğundan E3/E5 federatif round checkpoint formatını zorunlu kılmak bilimsel olarak gerekli değildir. Buna karşılık seçilen C/validation metrikleri, seçilmiş estimator state fingerprint’i, testte kullanılan estimator fingerprint’i, clean data/config, landmark/kernel/map ve Nyström provenance bağlanmalıdır. Estimator saklanacaksa ayrı immutable artifact, SHA-256 ve güvenli geçici-yazım/kapalı-handle atomik kayıt kullanılmalı; overwrite/resume fail-closed olmalıdır. Seçilmiş ve testte kullanılan state kimliği eşleşmelidir. Test metrikleri C seçiminin parçası olamaz.

## 12. Maliyet ve kaynak planı

Kernel outcome precompute’i, p’den bağımsız ideal devre outcome dağılımlarını aynı seed’de bir kez hesaplayıp beş readout olasılığı için yeniden kullanabilir. Her p için readout ağırlıklandırma, Kmm eigendecomposition/transform, train/validation/test mapping ve Gram/diagnostikler gerekir. Sonra p başına dört validation adayı ve seçilmiş estimator değerlendirmesi çalışır. Model fit sayısı kernel outcome değerlendirme sayısı değildir.

Her seed’de train/validation/test ve landmarklar için forward/reverse outcome olasılıklarının toplamı yaklaşık 27.1 MB float64 saklama gerektirir (600+1000+5000+16 çiftleri × 16 outcome). Train Gram yaklaşık 2.88 MB, validation-to-train 4.8 MB, test-to-train 24 MB float64’tır; feature map ve geçici matrisler ayrıca bellek kullanır. Tarihî E6’da yaklaşık 320.8 MiB peak RSS kaydı planlama bağlamıdır, clean çalışma için garanti değildir. Temiz kernel hesaplaması, farklı CPU/Python sürümleri ve rapor/IO süreleri nedeniyle gerçek çalışma süresi burada doğrulanamaz. Tarihî ölçümler yalnız kaba referanstır; planlamada koşuları paralelleştirmemek ve tek süreçte en az birkaç yüz MiB boş RAM payı bırakmak uygundur. Kesin süre/RSS clean koşu yapılmadan tahmin edilmiş sonuç olarak verilemez.

## 13. E6 clean için minimum uygulama dosyaları

Bu görevde hiçbir dosya oluşturulmamış, kod değiştirilmemiş ve test çalıştırılmamıştır. İleride minimum teknik uygulama:

1. src/clean_e6_runner.py — clean artifact/provenance, seed-p config doğrulama, map/kernel/SVC akışı, manifest ve fail-closed output.
2. scripts/run_clean_e6.py — açık config/seed/p/output, dry-run ve execute modu; dry-run output oluşturmaz.
3. configs/e6_clean_rare_readout_reference.yaml — p-grid, C-grid, landmark/diagnostic ve metric kurallarının frozen kaydı.
4. tests/test_clean_e6_runner.py — allowlist, artifact/hash eşleşmesi, p-specific cache key, output güvenliği, test-after-selection ve manifest kontrolleri.
5. Mevcut E6 kernel fonksiyonlarına odaklı birim testleri — p=0 ideal eşitliği, p=.1 analitik likelihood, 4-bit boyutu, invalid p, yön simetrizasyonu ve sabit-landmark/p’ye özgü map kimliği.

Mevcut E1–E5 runner davranışları değiştirilmemelidir. Tarihî src/e6_nystrom.py fonksiyonları yeniden kullanılabilir; clean input, cache, p-specific artifact kimlikleri ve metric/provenance sarmalaması yeni runner kapsamındadır.

## 14. Bilimsel sınırlamalar

Bu protokol yalnızca belirli ideal devre üzerinde analitik readout bit-flip olasılığının etkisini test eder. Donanım ölçümü, cihaz kalibrasyonu, gate noise, finite-shot varyansı, fiziksel istemci veya deployment robustness kanıtı sağlamaz. E1 clean model performansları başka bir estimator/protokoldür; p=0 clean E6 kontrolü olarak kullanılamaz. Üç seed aynı CICIoT2023 kaynağından türetilmiştir. Rare-Class quota doğal prevalans değildir ve düşük destekli sınıfların sonuçları sınırlıdır. Üç seed üzerinden bağımsız veri kümesi çıkarımı veya istatistiksel genelleme yapılmamalıdır.

## 15. Nihai kararlar

| Alan | Karar | Gerekçe |
|---|---|---|
| Scientific protocol | **FROZEN** | 15 koşul, analitik readout kanalı, SVC C grid/tie-break, shared landmarks, p-specific map, diagnostics ve leakage kuralları sabitlendi. |
| Implementation readiness | **NOT READY** | Clean E6 runner/config/CLI/test/output allowlist henüz yok; bu görev kod/test/dry-run geliştirmedi ve gerçek yürütme doğrulanmadı. |
| Historical E6 as clean evidence | **NOT ACCEPTED** | Tarihî E6 eski E4 split/map archive kullanıyor; clean E1 artifact kimliğiyle aynı değil. |
| RQ4 claim scope | **NARROWED** | Analitik simüle measurement-readout kanalının test edilen kernel ve merkezi IDS utility’si üzerindeki etkisiyle sınırlı. |

## 16. Sonraki teknik adım

Bir sonraki aşama yalnız clean E6 runner/CLI/config ve test altyapısını hazırlamak; önce clean artifact ile E1 preprocessing kimliğini doğrulayan preflight ve küçük sentetik readout testlerini eklemek olmalıdır. Bu hazırlık tamamlanmadan 15 koşuluk gerçek E6 matrisi başlatılmamalıdır. Bu rapor aşamasında E6 eğitimi, kernel matrisi, Nyström landmark üretimi, config, test veya dry-run oluşturulmadı.
