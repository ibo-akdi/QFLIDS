# QFL_IDS — Clean Experiment Revalidation Plan

**Tarih:** 28 Ekim 2026  
**Kapsam:** Mevcut makaledeki sonuçların temiz, içerik-bazında ayrık splitlerle hangi asgari deneylerle yeniden doğrulanması gerektiğinin planlanması.  
**Bu aşamada yapılmadı:** Model eğitimi, E1–E9 çalıştırması, kod değişikliği, tarihî sonuç veya makale değişikliği.

## 1. Yönetici özeti

`CLEAN_DATA_PROTOCOL_REPORT.md` ve `results/clean_data_validation/artifact_validation.json`, doğal dağılım ve nadir sınıf protokolleri için 42, 123 ve 2026 seed'lerinde oluşturulmuş 18 train/validation/test artifact'inin (her biri 600/1.000/5.000) üç split çiftinde içerik çakışması olmadığını doğruluyor. Bu, yeni örneklerin **içerik-bazında ayrık** olduğunu gösterir; kalıcı akış/olay kimliği olmadığı için fiziksel ağ olaylarının bağımsızlığını kanıtlamaz. Henüz bu artifact'lerle hiçbir model eğitilmedi.

Bu nedenle eski E1–E9 metrikleri temiz-protokol sonuçları değildir. Özellikle eski seed 42/123 arşivlerinde train/validation, train/test ve validation/test eşleşmeleri; seed 2026 testinde ise splitler arası eşleşme olmasa da test içi tekrarlar kaydedilmiştir (`DATA_INTEGRITY_FINAL_AUDIT.md`, §3). Eski metriklerin gerçek sayısal etkisi tahmin edilemez; temiz örneklerde yeniden değerlendirme yapılmadan bunlar bağımsız, leakage-robust test kanıtı sayılmamalıdır.

Minimum savunulabilir başlangıç **E1 merkezi baseline** olmalıdır: önce nadir sınıf temiz protokolünde seed 42 ile kontrollü pilot, sonra pilot başarılıysa üç seed'li E1; makalede doğal dağılım sonucu korunacaksa doğal protokol ayrı E1 kolu olarak çalıştırılmalıdır. E1 pilotu veri hattı, özellik dönüşümü ve klasik/kuantum kıyasını kontrol eder; E2–E9 iddialarını doğrulamaz. E1 tamamlanıp artefakt/hash ve test kapısı incelenmeden E2'ye geçilmemelidir.

## 2. Makale iddiaları ve deney eşleştirmesi

İncelenen ana metin `PAPER/QFL_IDS_SUBMISSION_FINAL.md` (özellikle §§1.6, 3–5 ve 5.11) ve denetim dosyalarıdır. Tablo numaraları bu makale sürümüne aittir.

| Makaledeki iddia / bulgu | Mevcut kanıt | Temiz yeniden doğrulama | Kanıt sınırı |
|---|---|---|---|
| Sabit dört-kübit fidelity kernel'in CICIoT2023 sınıflandırma davranışı ve klasik baseline'larla karşılaştırması | E1, Tablolar 7–8; birer seed, doğal ve rare-class protokolleri ayrı | E1 natural ve E1 rare-class | Natural örnekte train/validation'da Web, BruteForce, Malware yok; doğal testte bu sınıflar 3/1/0. Bu protokol nadir sınıf başarımını gösteremez. Rare testte Malware desteği 88. |
| Merkezi ve federatif Nyström modellerinin utility farkı | E2, E9 ve bazı matched-objective tanıları; E2 merkezi SVC ile federatif doğrusal optimizer farklı hedef/optimizasyon izleri kullanıyor | E2 rare-class, aynı temiz split/partition/map üzerinde | Performans farkı doğrudan yalnızca federasyona yüklenemez; hedef ve optimizasyon farkı raporda kalmalı. |
| Dirichlet heterojenliğinin ve gerçekleşen client dağılımının etkisi | E3, Tablolar 10–11 | E3; her alpha'da 3 seed ve aynı seed splitleri | Eski split çakışmaları temizlenmeli; alpha nominal parametresi yerine gerçekleşen JSD, sınıf eksikleri ve client destekleri de raporlanmalı. |
| Aggregation seçiminin etkisi (FedAvg, quality weighting, uniform, FedProx, coordinate median) | E4, Tablo 12 | E4; aynı temiz split, partition, landmark ve initialization eşleştirmesi | FedProx yerel amacı değiştirir; median üç clientte robust-statistical guarantee sağlamaz. |
| Epsilon/noise ile utility arasındaki ilişki ve DP kapsamı | E5, Tablo 13 | E5, yalnız iddia korunacaksa | Yalnız sınırlı update-transcript accountant'ı; end-to-end DP değil. Bütün kollarda aynı aggregation ve aynı veri/proses gerekir. |
| Measurement readout bit-flip koşullarında utility/kernel tanıları | E6, Tablo 14 | E6, yalnız noise robustness iddiası korunacaksa | Simüle bit-flip; fiziksel gate/device noise değil. |
| Yerel hesaplama heterojenliği ve partial participation | E7, Tablo 15 | E7; özgün ve budget-matched kollar ayrı | Tek süreçli simülasyon; bütçe eşitliği client başına veri maruziyetini eşitlemez. |
| Client sayısı/veri bütçesi ile utility ve maliyet | E8, Tablolar 16–17 | E8; E8-B için 1.200/2.400 clean train artifact'i ayrıca üretilmeli | E8 mevcut temiz artifact'leri 600 train ile sınırlı; 3–8 client yazılım simülasyonu fiziksel ölçeklenebilirlik kanıtı değildir. |
| Quality weighting bileşeninin FedAvg'ye göre etkisi | E9, Tablo 18; E4 ile kısmen örtüşür | Ayrı E9 zorunlu değil; aynı alpha=1 karşılaştırması temiz E4'e dahil edilebilir | E4 aynı temiz koşulu ve aynı iki kolu kapsarsa ayrı E9 tekrarının marjinal katkısı düşüktür. Ayrı makale ablation iddiası varsa E9 olarak açıkça ön-kayıt edilmelidir. |
| Federatif preprocessing istatistiklerinin uygulanabilirliği | Extended validation, Tablolar 19–20 ve `FEDERATED_PREPROCESSING_VALIDATION.md` | Yalnız bu katkı/iddia korunacaksa ayrı temiz preprocessing pilotu | Tarihî örnek arşivi ve farklı preprocessing yolu E1–E9 ile havuzlanamaz. Önceki test bir tam CICIoT temiz split doğrulaması değildir. |

Makalenin ayrı genişletilmiş iddiaları, E1–E9 kanıtıyla karıştırılmamalıdır: homogeneous/heterogeneous depolarizing noise (Tablo 20), binary/multiclass aggregation robustness (Tablolar 21–22), exact kernel/Nyström diagnostic (Tablo 23), federated preprocessing (Tablo 19) ve reduced-support NISQ/DP tanıları. Bu deneylerin tarihî veri kökeni veya örneklem bütçesi farklıdır; temiz veri kanıtı olarak yeniden kullanılmaları mümkün değildir.

## 3. E1–E9 yeniden çalıştırma gereklilik tablosu

Durumlar eski ölçümlerin **tarihî arşiv olarak korunması** ile yeni makale iddialarının temiz splitlerde yeniden doğrulanması arasındaki ayrımı ifade eder. “MUST RERUN”, yalnızca söz konusu iddia yeni makalede korunacaksa geçerlidir.

| Deney | Amaç / makaledeki çıktı | Eski veri durumu | Temiz protokol | Minimum tasarım | Paylaşılabilir hesaplama | Maliyet / karar |
|---|---|---|---|---|---|---|
| E1 | Merkezi klasik–PCA4–QKSVM baseline; T7–8 | Natural ham split NOT_VERIFIED; rare seed 42 arşivi overlap denetiminde etkilenmiş | Natural ve rare ayrı | Pilot: her biri s42; nihai iddia: korunacak protokol başına 3 seed | Seed/protokol içinde train-only scaler/PCA; aynı model grubunun train/test satırları | **MUST RERUN.** Ucuz başlangıç, tarihî pilot ~168 s natural / ~218 s rare. |
| E2 | Merkezi–yerel–federatif kıyas, FedAvg/quality weighting; T9 | s42/s123 overlap; s2026 cross-split temiz fakat test içi duplicate; eski splitler clean değildir | Rare-class (ana 9 sınıf kıyası) | Seed 42 pilot, sonra 42/123/2026; aynı split/client rows/Nyström map | Temiz E1 rare preprocessing; seed başına kernel/Nyström dönüşümü E2 kolları arasında | **MUST RERUN.** Tarihî üç seed toplam ~390 s; clean için yaklaşık aynı mertebe, donanım ve runner farkına bağlı. |
| E3 | Alpha/realized heterogeneity × aggregation; T10–11 | E2 arşivlerine bağlı, eski splitler etkilenmiş | Rare-class | İddia korunursa 3 seed × α={0.1,0.5,1,10}; en az FedAvg ve quality-weighted kollar | Her seed preprocess/map; her alpha için partition, iki aggregation koluna ortak | **CONDITIONAL.** 24 federatif koşul (+ central controls); maliyet E2'den belirgin fazla, kesin clean runtime yok. |
| E4 | Beş aggregation yöntemi × α={0.1,1}; T12 | E2/E4 arşivlerine bağlı, temiz değil | Rare-class | İddia korunursa 3 seed × 2 alpha × 5 method; μ adayları varsa validation-only | Seed/alpha partition ve map tüm uygun yöntemlerde eşleşir; FedProx ayrı yerel amaç olarak tutulur | **CONDITIONAL.** 30 temel koşul; E3 alpha 0.1/1 FedAvg kolları yalnız hash/protokol tamamen aynıysa yeniden kullanılabilir. |
| E5 | Update clipping/Gaussian noise–utility; T13 | E2/E5 arşivlerinde referans split bağlantısı var, clean değil | Rare-class | İddia korunursa 3 seed × DP-off/4 ε; tüm kollarda uniform aggregation, C=1, toplam δ=1e-5 ve açık muhasebe | Aynı seed split, partition, map; noise örnekleri güvenli RNG ile yeni | **CONDITIONAL.** 15 koşul, ayrıca round-wise accounting; yeni noise çekilişi nedeniyle bit düzeyinde tekrar beklenmez. |
| E6 | Readout bit-flip duyarlılığı; T14 | E4 arşivine bağlı; eski splitler temiz değil | Rare-class | İddia korunursa 3 seed × p={0,.001,.01,.05,.1}, validation-only C seçimi | Seed başına clean map/landmark ve veri; p=0 referansı eşleşir | **CONDITIONAL.** 15 koşul; quantum kernel hesapları nedeniyle orta-yüksek maliyet. |
| E7 | Compute budget/participation heterogeneity; T15 | E4 taban splitine bağlı | Rare-class | İddia korunursa 3 seed × H0–H3 + budget-matched controls | Seed bazında split/partition ve aynı katılım takvimi | **CONDITIONAL.** En az 18+ koşul; süre ve payload yeniden ölçülür, fiziksel ağ sonucu değildir. |
| E8 | Client count ve train size scalability; T16–17 | Referans v2 E2 splitlerine bağlı; 600/1200/2400 kollarının tamamı clean değil | Rare-class, ayrıca daha büyük clean train örnekleri | İddia korunursa 3 seed × client 3/5/8 ve train 600/1200/2400; E8-B için daha büyük örnek materyalizasyonu | E8-A train 600 aynı; E8-B nested clean train örnekleri, test/val aynı | **CONDITIONAL.** 18 temel koşul; mevcut clean artifact seti 1200/2400'ü karşılamaz. Tek süreçli simülasyon sınırı korunur. |
| E9 | FedAvg vs quality weight ablation; T18 | E4/E2 rare arşivlerine bağlı | Rare-class, α=1 | E4 içinde aynı iki kol varsa ayrı tekrar gereksiz; bağımsız iddia için 3 seed | E4 α=1 hash-identical kollar | **CONDITIONAL / E4'e birleştirilebilir.** Ayrı E9 ancak önceden tanımlı farklı ablation sorusu varsa. |

### Öncelik kararı

- **MUST RERUN:** E1 (makalede yer alan her iki örnekleme protokolü, ayrı raporla) ve E2 (rare-class, federatif ana iddia). Önce seed-42 pilot kapısı; yayın/tezde karşılaştırmalı ana sonuç olarak kalacaklarsa 3 seed'li temiz doğrulama.
- **CONDITIONAL:** E3–E8, ayrıca E9'un E4'ten ayrı bir iddia olarak tutulması; federatif preprocessing, noise/aggregation robustness ve exact-kernel/Nyström extended validation. Bunlar ancak ilgili iddia makalede kalacaksa temiz veride yeniden yapılmalı.
- **HISTORICAL ONLY:** Mevcut E1–E9 ve extended validation metrikleri temiz sonuç diye etiketlenmemeli. Eski arşivler tarihî kayıt/karşılaştırma amaçlı saklanabilir; eski pilot, 18/180 örnek tanı veya aynı split'i tekrar kullanan “üç seed” etiketi bağımsız temiz kanıt sayılmaz.

## 4. Clean Natural ve Rare-class kullanım planı

Her iki hazır YAML 600/1.000/5.000 kullanır ve `clean_protocol` ile `results/clean_data_validation/` artifact'lerine bağlanır. Tüm 18 NPZ dosyası artifact denetiminde 0 cross-split overlap göstermiştir. `GlobalPreprocessor.fit(X_train)` yalnızca train'e uygulanır; validation/test transform edilir. Temiz loader kimlik ve split ayrıklığını fail-closed doğrular.

| Protokol | Train grouped supports (Benign/DDoS/DoS/Mirai/Recon/Spoofing/Web/BruteForce/Malware) | Test grouped supports | Bilimsel kullanım |
|---|---|---|---|
| Natural | 14/438/104/34/4/6/0/0/0 | 118/3637/868/284/37/52/3/1/0 | Kaynak öncelik dağılımı altında genel baseline; Web/BruteForce çok az, Malware yok. Bu üç sınıfta recall iddiası kurulamaz. |
| Rare-class | 10/356/64/30/50/20/50/10/10 | 100/2825/501/300/453/200/433/100/88 | Dokuz gruplu sınıf metrikleri için daha elverişli; sınıf önceliği doğal değil. Malware 88, talep edilen 100 değil; sonuç bu gerçek destekle raporlanmalı. |

Sınıflandırma görevi ve metrik etiketleri bütün modellerde sabit olmalı. Macro-F1 için sınıf etiket kümesi (sabit dokuz sınıf mı, testte/trainde gözlenen sınıflar mı) açıkça yazılmalı; zero-support sınıflar `zero_division` politikasıyla birlikte raporlanmalı. Natural ve rare sonuçlar tek ortalamada birleştirilmemeli. Nadir sınıf iddiası için rare-class protokol ana değerlendirmedir; natural testte olmayan Malware örneği başarı/başarısızlık olarak puanlanamaz.

## 5. Temiz deney öncesi teknik kapılar ve riskler

| Kontrol | Mevcut kanıt / risk | Uygulanabilir kontrol (deney başlamadan) |
|---|---|---|
| Clean YAML örneklemi | `clean_protocol` değerleri ve 600/1000/5000 istekleri doğru. Artifact'ler all-seed mevcut. | Her çalıştırma manifestine protokol, seed, config hash, üç split sample hash'i ve support tablosu yazdır; yükleme sonrası hashleri doğrula. |
| Tarihî cache/sonuç yeniden kullanımı | Genel `run_experiments.py` cache imzası config, implementation ve kaynak CSV fingerprint'i üzerinden resume edebilir. Tarihî özel E2–E9 scriptleri ise çoğunlukla eski YAML ve sabit arşiv/output yollarını doğrudan kullanır. Temiz YAML tek başına bu runner'ları temiz yapmaz. | E1/E2 için clean artifact okuduğu doğrulanmış runner yolu seçilmeli; resume/cache kapatılmalı veya temiz-protokol hashleriyle benzersiz yeni output kökü kullanılmalı. Var olan sonuç köklerine yazılmamalı. “Cache hit” durumunda split/manifest hash eşleşmeden çalıştırma kabul edilmemeli. |
| Scaler/PCA | Temiz loader `GlobalPreprocessor.fit(X_train)` kullanır; mevcut altı loader doğrulaması bu yolu çalıştırmış. | Model runner'ının bu fonksiyonu çağırdığını ve seed'e özel yeni preprocessor kaydettiğini doğrula; `loader_validation/preprocessor.pkl` deneyde yanlışlıkla yüklenmemeli. |
| Nyström landmark | Clean YAML `landmark_source: synthetic`; veri dışı, seed'li anchor üretimi test satırına bakmıyor. | Her model kolunda aynı seed için landmark ve dönüşüm hash'i; train-only kaynak kullanılacaksa yalnız train satırları. Validation/test landmark veya PCA fit'e girmemeli. |
| E1/E2 model eşleşmesi | E1 merkezî tam kernel, E2 merkezî Nyström SVC ve federatif doğrusal optimizer farklı temsil/amaçlar içerebilir. | “Aynı veri” yanında aynı özellik/map koşulunu ve farklı hedef/optimizasyonu ayrıca belgele; performans farkını tek başına FL etkisi diye yorumlama. |
| Eski ayarların clean YAML varsayılanlarına taşınması | `academic_rare_class_clean.yaml` federated default'ları tarihî E2 referansıyla aynı değil (ör. 2 round, 8 landmark, `fed_class_noise`, `kernel_subsample=64`; natural clean'de `kernel_subsample=9`). | E1 merkezî için ilgili parametreler; E2 için rank=16, subsample=64, lr=.20, local epochs=3, rounds=5, regularization=.20, Crammer–Singer, sample-weighted FedAvg gibi referans değerleri açıkça manifestten tanımla. YAML default'unu sessizce E2 protokolü sanma. |
| Split eşleşmesi | Her temiz protokol/seed için modeller aynı artifact'leri kullanabilir; natural ve rare farklı örneklerdir. | Model kolları arasında split hashlerinin birebir aynı olduğunu assert et. Natural–rare arasında eşleşme iddiası kurma. |
| Validation/test disiplini | E2 manifestinde tarihî protokol validation Macro-F1 seçimi ve testin son değerlendirme olduğunu kaydediyor. | Temiz runner'da C/checkpoint seçimi yalnız validation'dan; test tahmini seçim dondurulduktan sonra bir kez. Test metriklerine göre tekrar eğitim/ayar seçilmemeli. |
| Macro-F1/sınıf desteği | Rare clean test Malware=88; natural test Malware=0. Zero support açık risk. | Sabit class ordering, confusion matrix ve per-class support; Macro-F1 hesap tanımı ile zero-support davranışını manifestte sabitle. |
| Ön işleme ve veri yerelliği | Tarihî E1–E9 preprocessing'i merkezi; opt-in federatif preprocessing ayrı. | Temiz E1/E2 merkezi preprocessor kullanırsa bunu FL client-local preprocessing iddiası gibi sunma. Federatif preprocessing ayrı iddia ve ayrı deneydir. |
| Kaynak olay kimliği | Clean protokol feature-content groups ile ayrık; kalıcı event/flow ID yok. | Sonuçları içerik-bazında temiz olarak adlandır; olay düzeyinde bağımsızlık doğrulanmadığını her raporda koru. |

Kod değiştirilmeden önce bu kapıların runner seviyesinde doğrulanması gerekecek. Bu plan aşamasında runner uyarlaması yapılmadı.

## 6. Minimum zorunlu deney listesi ve hesaplama bütçesi

### MUST RERUN: E1

1. **Ön pilot:** rare-class, seed 42, 600/1.000/5.000. Klasik ham özellik, PCA4 klasik modeller ve merkezî QKSVM; aynı satır eşleşmesi korunur. Sabit dört-qubit IQP/fidelity map; gürültü kapalı. Hyperparameter seçimi gerekiyorsa yalnız validation.
2. **Pilot kapısı geçerse:** rare-class E1'i seed 42/123/2026'da çalıştırıp seed bazında ve ortalama ± örnek SD olarak raporla.
3. Makaledeki natural-prior E1 iddiasını korumak için natural-prior E1'i ayrıca, ilk aşamada seed 42 pilotuyla; ana sayısal iddia korunacaksa sonra üç seed ile yürüt. Bu kol rare-class E1 ile birleştirilmez.

E1 doğal ve rare seed-42 tarihî run süreleri sırasıyla 168.2 s ve 218.2 s olarak manifestlere kaydedilmiştir. Eski E1 üç seed'li değildir. Bu eski süreler referans tahminidir; clean loader ve cache/runner düzeni nedeniyle yeni süre garanti edilmez. İki protokolün her birini üç seed çalıştırmak için kabaca 20 dakika model zamanı beklenebilir (6 × tarihî tek-seed süreleri ≈ 19.3 dk); veri okuma, kernel cache, sistem yükü ve tekrarlar ek süre getirebilir. İlk rare seed-42 pilotu yaklaşık 4 dakika düzeyinde planlanabilir.

### MUST RERUN: E2

E1 rare clean split'leriyle uyumlu üç seed'li federatif doğrulama: merkezi Nyström rank-16 SVC kontrolü, en az sample-weighted FedAvg; makaledeki quality-weighted kol korunacaksa aynı koşulda ikinci kol. Her seed'de identical train/val/test, client partition, landmark/transform ve başlangıç parametreleri. Checkpoint validation Macro-F1 ile seçilir. Merkezî SVC'nin federatif doğrusal optimizer ile hedef/optimizasyon farkı sonuç yorumunda ayrıca belirtilir.

Tarihî E2 üç seed manifestinde toplam `runtime_sec_total ≈390.3 s` (~6.5 dk) kaydedilmiştir. Temiz E2'nin üç-seed temel çalışma bütçesi için bu, kaba planlama referansıdır; farklı kernel cache ve clean loader nedeniyle ölçülmüş clean süre sayılmaz. E1 rare ve E2 aynı temiz seed splitlerini kullandığında preprocessing ve uygun kernel/Nyström feature build'leri hash/ayar eşleşmesiyle kontrollü paylaşılabilir; modeller/test sonuçları ise uygun protokol dışında paylaşılmaz.

### Hangi diğer deneyler ne zaman gerekli?

E1/E2 temiz pilotları protokol ve temel iddiaları doğrular. **E3 Non-IID, E4 aggregation, E5 DP, E6 readout, E7 heterojenlik, E8 scalability ve E9 ablation bulgularını doğrulamaz.** Bu iddialar yeni makalede kalacaksa her ilgili koşul ayrı temiz eşleştirilmiş tasarımla çalıştırılmalıdır. İlk E1 pilotu başarısızsa E2–E9'a otomatik geçilmemelidir; protokol/etiket/metrik ve runner uyumu düzeltilip yeniden pilot gerekir.

## 7. Extended validation deneylerinin durumu

| Extended validation grubu | Kayıtlı durum | Temiz veri planı | Karar |
|---|---|---|---|
| Federated preprocessing pilot | Tarihî örnek arşivinde ayrı yol, bir-seed implementation/transform kontrolü | Client partition'dan sonra train-only istatistik ve clean splitle yeniden doğrula; ham istatistik/metadata'nın korunmadığı sınırlılığı belirt | Yalnız bu teknik iddia makalede kalacaksa **CONDITIONAL**; E1/E2 yerine geçmez. |
| Homogeneous vs heterogeneous depolarizing noise | 24/24 tamam; rapordaki “three seed” etiketleri E4 seed-42 arşivine bağlı, bağımsız veri seed'leri değil | Üç temiz sample seed'i × iki eşleştirilmiş profile × dört aggregation; aynı noise channel family, ortalama şiddeti eşleştirilmiş | Gürültü heterojenliği iddiası tutulursa **CONDITIONAL RERUN**. |
| Aggregation robustness (binary/multiclass × IID/α × dört yöntem) | 96/96; ortak tarihî test satırları ve federated preprocessing; üç seed bağımsız test popülasyonu değil | Binary ve 9-class ayrı task; temiz splitlerde yöntem eşleşmesi; her alpha/client dağılımını sakla | Bu geniş iddia tutulursa **CONDITIONAL RERUN**. E4 dar kapsamını otomatik olarak karşılamaz. |
| Exact kernel vs Nyström | 90/90 örnekli, seed-42 küçük tanı | Aynı temiz train/val/test ve validation seçimiyle; maliyet/matris boyutu sınırlaması önceden belirlenmeli | Nyström yakınsaklığı veya hata etkisi iddiası korunuyorsa **CONDITIONAL**; eski küçük test genel kanıt değil. |
| NISQ expanded channels | 18 train/18 test, tek seed; bazı gürültülü Gram matrisleri PSD kontrolünü geçmemiş | Genişletmek istenirse kanal bazında ve temiz splitlerde yeniden tasarla; PSD onarım politikasını önceden belirle | Robustness/physical NISQ iddiası için eski sonuç **HISTORICAL ONLY**; physical device yok. |
| DP/privacy/data locality diagnostics | DP kapsamı sınırlı; privacy/reproducibility kontrolleri ve preprocessing istatistikleri farklı mesaj akışları | Temiz utility verisi ancak tehdit modeli, uniform aggregation, update transcript ve gizlilik dışı çıktılar net biçimde ayrılarak | DP veya client-local preprocessing iddiası korunuyorsa **CONDITIONAL**; end-to-end guarantee hiçbir aşamada varsayılmaz. |
| E8 pilot sensitivity / other old smoke | Küçük pilot veya eski split'e bağlı | Temiz ana E8 tasarımı içinde yeterli destekle yeniden değerlendir | Eski küçük tanılar **HISTORICAL ONLY**, yalnız hata ayıklama bağlamında. |

## 8. Seed planı ve istatistiksel yorum

- Her temiz protokol için seed 42 ilk **yürütme/uyumluluk pilotu**; başarının önceden tanımlı koşulları geçmesi ardından 123 ve 2026 eklenir.
- E1 natural ve rare seed örnekleri protokol içinde farklı kimliklerde, fakat bunlar olay ID'si olmadığından bağımsız fiziksel olay popülasyonları kanıtı değildir.
- E2–E9 yöntem karşılaştırmaları seed içinde eşleştirilmiş split ve gerekiyorsa client partition/map hashleriyle yapılır. Seed'ler aynı kaynaktan örneklenmiş aynı test popülasyonu değildir/olabilir; sonuçlar için bağımsız veri tekrarları varsayımı kurulmaz.
- Üç seed için ortalama, örnek standart sapması (ddof=1) ve seed-bazlı paired farklar raporlanır. Üç eşleştirilmiş değer güçlü p-değeri/üstünlük kanıtı olarak sunulmaz; güven aralığı eklenirse df=2 ve kırılgan tanımlayıcı aralık olduğu yazılır.
- Class-wise Recall/F1 support ile birlikte verilir; rare test Malware desteği 88, natural ise 0. Düşük/olmayan support'lar başarı iddiasına dönüştürülmez.

## 9. İlk pilot deney önerisi

### Öneri: E1 rare-class, seed 42

**Neden E1 önce?** E1 merkezi baseline ve PCA4/kuantum özellik sözleşmesini federatif optimizer'dan bağımsız şekilde doğrular. Böylece olası sorunlar temiz artifact yükleme, sınıf kodlaması, train-only preprocessing, model feature eşitliği, val seçimi veya QKSVM kernel hesaplaması katmanında sınırlandırılır. E2 ise bunlara ilaveten client partition, Nyström, federatif update, aggregation ve round checkpointing içerir; E1 doğrulanmadan E2'ye başlamak hata kaynağını çoğaltır.

**Neden rare-class pilot?** Dokuz grubun tamamı train'de desteklidir (özellikle BruteForce/Malware 10'ar; test Malware=88). Natural örnekleme gerçek dengesiz önceliği korur ama Web/BruteForce/Malware için train desteği sıfırdır ve testte 3/1/0'dır. Bu yüzden rare E1, ilk kontrollü model karşılaştırmasında her grubun en azından temsil edildiği daha tanısal seçenektir. Natural E1 ayrı olarak çalışmalıdır ve doğal dağılım performansı olarak değerlendirilmelidir.

| Pilot öğesi | Önceden belirlenmiş öneri |
|---|---|
| Soru | Temiz, content-disjoint rare-class sample üzerinde klasik ham/PCA4 ve sabit dört-kübit QKSVM aynı train/test örneklerinde doğru çalışıyor mu; QKSVM'nin tarihî sınırlı ayrıştırma davranışı tekrarlanıyor mu? |
| Veri | `academic_rare_class_clean.yaml`, seed 42; 600/1.000/5.000; split hash/support manifest'ten doğrula. |
| Ölçümler | Accuracy, Balanced Accuracy, Macro-F1, dokuz sınıfın Precision/Recall/F1/support, confusion matrix, fit/inference ve kernel zamanı; uygun skor varsa ROC/PR. |
| Seçim | Sabit önceden belirlenmiş klasik ayarlar veya validation-only sınırlı grid; test bir kez nihai değerlendirme. PCA/scaler train-only. |
| Başarı koşulu | Çalışma clean artifact'leri kullanır; sıfır overlap/hash assert'i geçer; modellerde satır hashleri aynıdır; val/test rolü korunur; manifest, metric ve output yeni benzersiz klasörde tamamlanır; test suite run başlamadan önceki mevcut 169-test baseline ile uyumludur (bu plan aşamasında tekrar çalıştırılmadı). |
| Başarısızlık/stop koşulu | Missing/duplicate/overlap/hash mismatch, yanlış sample size/support, stale cache hit, validation/test fit/selection, test leakage, model kollarında farklı rows veya output overwrite: pilot durdurulur, sonuç akademik metrik olarak raporlanmaz. |
| İlk pilot sonrası | Önce manifest, supports, row equality, PCA fit provenance ve output provenance incelenir. Geçerse aynı clean protokolün 123/2026 seed'leri ve ayrı natural seed-42 E1 planlanır. E2–E9 bu kapıdan önce başlamaz. |

Pilot, E1'in algoritmik/akademik sonucu için tek başına seed genellemesi sağlamaz; esasen temiz protokolde merkezi karşılaştırmanın çalıştığını ve tarihî E1 bulgusunun ne yönde değiştiğini gösteren bir doğrulama koşusudur.

## 10. Hesaplama maliyeti ve uygulanabilir sonraki adım

Doğrudan kayıtlı en yakın süreler: E1 natural 168.16 s ve E1 rare 218.18 s (`results/academic_e1_*/*manifest.json`); E2 üç seed toplam 390.30 s (`results/e2_multiseed_aggregation_seed42_123_2026_20261020/manifest.json`). Bunlar tarihî split/runner çalışmalarıdır. Clean E1 pilotu için yaklaşık 3–5 dakika; clean E2 3-seed temel karşılaştırması için yaklaşık 6–10 dakika planlama aralığı makuldür; ölçülmüş clean süresi değildir. E1'in iki protokolünü üç seed çalıştırmak yaklaşık 20 dakika model zamanı seviyesindedir. Kernel/cache ve host yükü aralığı değiştirebilir. Çalışma ortamı raporlarında sabit bir donanım profili bulunmadığından donanım kapasitesi veya duvar saati garantisi verilmemiştir.

E3: 24 aggregation koşulu; E4: 30 temel koşul; E5/E6: her biri 15 koşul; E7: en az 18 senaryo-seed; E8: 18 koşul (E8-B için temiz 1.200/2.400 örnekleri ek materyalize edilmeden başlayamaz). Bu sayılar yaklaşık runner koşusu sayısıdır, süre tahmini değildir. Bütün geniş koşulların toplam süresi için mevcut clean benchmark yoktur; ilk E1/E2 pilotlarındaki gerçek clean runtime kaydedilmeden kesin toplam süre tahmin edilmemelidir.

**Uygulanabilir sonraki adım:** Bu belge onaylandıktan sonra yalnızca nadir sınıf seed-42 E1 pilotu için temiz artifact'leri okuduğu ve eski output/cache kullanmadığı doğrulanmış bir runner seçilmeli; çalıştırma manifesti en az `config_sha256`, `implementation_sha256`, protokol, seed, train/val/test artifact ve identity hashleri, class supports, preprocessing fit split, landmark/transform hashleri, model ayarları, validation seçim kuralı, test rolü ve benzersiz output path'i içermelidir. Ardından kullanıcı onayıyla pilot yürütülür; başarılı pilot sonucu E2–E9 için toplu izin sayılmaz.

## 11. Sonuç ve karar

1. **E1 mi E2 mi?** E1 merkezi baseline önce; önce rare-class seed-42 pilotu.
2. **Natural mı rare-class mı?** İlk pilot rare-class, çünkü dokuz grouped class train'de temsil ediliyor. Natural E1 ayrı ve gerekli; natural protokolde nadir sınıf performansı yorumlanamaz.
3. **Hangi seed?** Seed 42, yalnızca pipeline/pilot doğrulaması için; sonrasında 123 ve 2026.
4. **Pilotun bilimsel sorusu?** Temiz, içerik-bazında ayrık örneklerde merkezî klasik/PCA4/QKSVM kıyasının tekrarlanabilir protokolle çalışıp çalışmadığı.
5. **Başarı/stop?** Hash/split equality, train-only fit, doğru supports, validation-only seçim ve yeni output path'i başarı kapılarıdır; veri/runner/cache uyuşmazlığı stop sebebidir.
6. **Pilot tamamlanmadan ne başlamamalı?** E2 ve bütün E3–E9/extended model koşuları.

### Nihai değerlendirme

Temiz veri **örnekleme ve içerik ayrıklığı** aşaması tamamlanmıştır; temiz-protokolde predictive validity henüz **NOT VERIFIED** durumundadır. Makalenin eski sayısal sonuçları temiz diye taşınmamalı. Öncelikli minimum yeniden doğrulama E1 (natural ve rare ayrı) ile E2'dir. E3–E9 ve extended validations yalnızca makalede korunacak iddialara göre koşullu olarak planlanmalı; hiçbir E1/E2 pilotu bu sonraki iddiaların kanıtı yerine geçmez. Olay kimliği ve süreç/donanım izolasyonu sınırlılıkları yeniden raporlamada korunmalıdır.

## Kaynak dosyalar

- `CLEAN_DATA_PROTOCOL_REPORT.md`
- `DATA_INTEGRITY_FINAL_AUDIT.md`
- `configs/academic_natural_clean.yaml`, `configs/academic_rare_class_clean.yaml`
- `results/clean_data_validation/artifact_validation.json`, `clean_protocol_summary.json`, `class_supports.csv`, per-seed `manifest.json`
- `PAPER/QFL_IDS_SUBMISSION_FINAL.md` (özellikle Tables 7–23, §§3.2, 4, 5.1–5.11)
- `FINAL_REQUIREMENTS_COMPLIANCE_REPORT.md`, `PROJECT_REQUIREMENTS_GAP_ANALYSIS.md`
- `HOMOGENEOUS_HETEROGENEOUS_NOISE_VALIDATION.md`, `AGGREGATION_ROBUSTNESS_VALIDATION.md`, `FEDERATED_PREPROCESSING_VALIDATION.md`
- `src/data_pipeline.py`, `src/config.py`, `run_experiments.py`, `scripts/run_e2_multiseed_aggregation.py`, E3–E9 runner scripts
