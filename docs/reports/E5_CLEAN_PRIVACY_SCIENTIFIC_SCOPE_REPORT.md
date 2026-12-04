# E5 Clean Privacy / Differential Privacy Bilimsel Kapsam Raporu

**Tarih:** 29 Ekim 2026  
**İncelenen proje:** QFL_IDS  
**Karar:** **B — REQUIRED WITH NARROWED CLAIMS**  
**Clean E5 yürütme hazırlığı:** **NOT READY**  
**Bu incelemede eğitim, runner değişikliği, config değişikliği veya dry-run yapılmadı.**

## 1. Yönetici özeti

E5'in gerçek deneysel sorusu, belirli bir federatif model güncellemesine kırpma ve Gaussian gürültü uygulandığında sınıflandırma faydasının nasıl değiştiğidir. Kod, istemci tarafında yerel optimizasyonun ürettiği birleşik katsayı ve bias güncellemesini ortak L2 normu ile kırpıyor; sonra analitik Gaussian mekanizması için seçilen hedef ε ve δ'ya göre gürültü standart sapmasını kalibre ediyor. Bu **DP-SGD değildir**: örnek başına gradyan kırpma/gürültü yoktur. E5'in üç-seed koşularında DP-on kolları hem clipping hem gürültü kullanırken DP-off kolu ikisini de kullanmıyor; bu yüzden tarihî çoklu-seed karşılaştırması gürültü etkisini clipping etkisinden tüm seed'lerde tek başına ayırmıyor.

Kodda muhasebe bileşeni vardır: sabit katılan bir istemcinin tüm eğitim verisi için replacement adjacency varsayımı, `C=1` ortak L2 clipping, duyarlılık üst sınırı `2C`, her istemci için beş ardışık round'da temel bileşim ve `δ=10⁻⁵` hedefi. Epsilon, ölçülen çıktıdan çıkarılmıyor; girdi/hedef olarak veriliyor ve her round için `ε/5`, `δ/5` kullanılarak Gaussian standart sapması analitik kalibratörde çözülüyor. Bu, ideal Gaussian mekanizması için koşullu bir **hedef client-level update transcript muhasebesidir**. Sonuç klasörünün kendi beyanı da uygulanmış/formal DP garantisi veya uçtan uca DP iddiasında bulunmuyor. Gerçek deney ise tek süreçte simüle edildiği, aynı süreç ham client verilerine erişebildiği, Gaussian örnekleyicinin sonlu hassasiyet uygulamasının bağımsız biçimde doğrulanmadığı ve çok sayıda çıktı muhasebe kapsamı dışında kaldığı için uygulama/dağıtım düzeyinde formal güvence göstermez.

Makaledeki E5 fayda bulguları tarihî 600/1.000/5.000 rare-class örneklemleri üzerinde üç seed ile kaydedilmiştir; clean E5 değildir. Temiz veride E5'in utility iddiaları tutulacaksa clean bir tekrar gereklidir. Önerilen kapsam, iddiayı “belirlenen client-update clipping/noise protokolü altındaki utility değişimi” ile sınırlandırmak ve clipping'i gürültüden ayıran bir kontrol eklemektir. Clean koşular için henüz izinli/izole runner veya doğrulanmış preflight yoktur.

## 2. İncelenen dosyalar ve uygulama izleri

Başlıca kaynaklar:

- `scripts/run_e5_dp_pilot.py`: seed 42, alpha 1.0 mekanizma tanı pilotu; clipping-off, clipping-only ve dört epsilon/gürültü koşulu.
- `scripts/run_e5_dp_multiseed_utility.py`: makaledeki E5 çoklu-seed sonuçlarının üretim kodu; seed 42/123/2026, `dp_off` ve dört epsilon koşulu.
- `scripts/run_e5_dp_security_audit.py`: secure RNG kullanan seed-42 mekanizma/audit koşusu.
- `src/federation.py`: Gaussian kalibrasyonu, ortak update clipping ve client round DP yolunun uygulanması.
- `configs/privacy_dp.yaml`: genel/erken DP sweep konfigürasyonu; E5 çoklu-seed runner'ının gerçek çalışma konfigürasyonu değildir.
- `tests/test_core.py`: analitik Gaussian, clipping, temel bileşim ve federasyon metadata testleri.
- `tests/test_privacy_reproducibility.py`: payload minimizasyonu ve tek süreçte çalışma sınırı testleri.
- `results/e5_dp_multiseed_utility_20261021/results.json`, `REPORT.md`, `PRIVACY_POLICY.md`: makaledeki E5 üç-seed fayda sonuçları ve privacy scope beyanı.
- `results/e5_dp_mechanism_diagnostic_seed42_alpha1_20261020/`: eski seed-42 tanı çıktıları.
- `results/e5_dp_security_audit_seed42_alpha1_20261021/`: ayrı secure-RNG seed-42 denetim çıktıları.
- `PAPER/QFL_IDS_SUBMISSION_FINAL.md`, §5.5, Table 13; §2.5; §6.4 ve RQ3.

`src/privacy.py` ve `src/security_agent.py` dosyaları mevcut değildir. Gizlilik uygulaması esas olarak `src/federation.py` içindedir; dosya adından DP-SGD veya ayrı güvenlik ajanı bulunduğu sonucu çıkarılamaz.

## 3. E5'in gerçek amacı ve koşu geçmişi

### 3.1 Makaledeki hipotez ve bulgu

Makale §5.5/Tablo 13, üç seed ve dört ε ayarında DP-off referansına karşı utility değişimini inceliyor. Üç-seed raporunda Macro-F1 ortalamaları DP-off için `0.1653 ± 0.0302`; ε=0.5, 1, 2, 5 için sırasıyla `0.0441 ± 0.0384`, `0.0335 ± 0.0114`, `0.0838 ± 0.0159`, `0.0691 ± 0.0604`. Her epsilon kolundaki eşleştirilmiş Macro-F1 farkı üç seed'in her birinde negatiftir; ε ile fayda arasında monoton sıra yoktur. Bunlar tarihî veri üzerinde **utility gözlemleridir**, clean sonuç değildir.

### 3.2 Tarihî üç-seed protokolü

| Parametre | Kaynaktan doğrulanan değer | Kaynak / yorum |
|---|---|---|
| Seed | 42, 123, 2026 | `run_e5_dp_multiseed_utility.py`, `results.json` |
| Veri/protokol | Rare-class, her seed train/validation/test = 600/1.000/5.000; alpha 1.0 | Eski E4 `fixed_splits_and_map.npz` ve alpha-1 client partition arşivi kullanılmış; clean artifact değil |
| İstemciler/katılım | 3; her round'da tüm istemciler | Kodda istemci başına update; sampling amplification yok |
| Aggregation | Uniform, her round `[1/3,1/3,1/3]` kontrolü | E5'e özgü; E2/E3 aggregation sonucu bunun yerine kullanılamaz |
| Model/kernel | Sabit 4-qubit fidelity kernel; synthetic landmark; Nyström rank 16; kernel subsample 64 | Üç-seed `results.json` ve runner |
| Yerel optimizasyon | SGD, 3 epoch, lr 0.20, regularization 0.20, Crammer–Singer | Runner'da açık parametreler |
| Tur/checkpoint | 5 round; validation Macro-F1 en yüksek round seçilmiş, eşitlikte erken round | Test özellikleri/etiketleri bütün seçimler dondurulduktan sonra kullanılıyor |
| Koşullar | `dp_off`; ε=0.5, 1, 2, 5 | Çoklu-seed scriptinde 5 koşul; pilotta ayrıca clipping-only kontrolü vardır |
| δ ve clipping | δ hedefi `10⁻⁵`; ortak update L2 clipping C=1.0 | DP kollarında; `dp_off` kolunda clipping uygulanmıyor |
| DP RNG | `secure`: `secrets.SystemRandom` üzerinden OS kaynaklı rastgelelik | Aynı data seed tekrarında aynı gürültü örneği garanti edilmez |
| Epsilon'ın anlamı | Hedef toplam ε; kalibratör her round için ε/5 ve δ/5 kullanır | Epsilon, veriden tahmin edilen metrik değildir; hedef girdi |
| Kaynak config | `configs/academic_rare_class.yaml` ve eski E4 split/map artefaktları | `configs/privacy_dp.yaml` E5 çoklu-seed runner'ının çalışma protokolü değildir |

`configs/privacy_dp.yaml` farklı bir erken/genel ayardır: binary görev, 200/60/80 örnek, alpha=.5, 3 round, `fed_class_noise`, epsilon=4 ve `simulation` RNG belirtir. Bu dosyanın E5 makale tablosundaki parametreler gibi gösterilmesi hatalı olur. Erken `run_e5_dp_pilot.py` ayrıca seed=42, epsilon `{0.5,1,2,5}`, delta `10⁻⁵`, C=1 ve beş round kullanmış; DP gürültüsünü `simulation` RNG ile üretmiş ve tanı amaçlı norm/noise-seed alanlarını saklamıştır. Daha sonraki üç-seed utility ve secure audit koşuları `secure` RNG kullanır. Bu farklı artefakt nesilleri tek bir aynı koşu gibi birleştirilmemelidir.

## 4. DP uygulaması: matematiksel ve kod düzeyi inceleme

### 4.1 Neye gürültü ekleniyor?

`FedQKSVMClient.local_round` yerel SGD sonrasında istemcinin katsayı ve bias parametre deltalarını (`W_local−W_global`, `b_local−b_global`) oluşturuyor. `privacy_mode="dp"` olduğunda `privatize_client_model_delta` bunların birleştirilmiş vektörünü clipping ve Gaussian gürültüden geçiriyor; server'a iletilen update budur. Gürültü **örnek başına gradyanlara, ham dataya, quantum kernel'e veya modelin her ağırlığına bağımsız bir DP-SGD işlemi olarak** eklenmiyor. Model-delta mekanizmasıdır; DP-SGD adı kullanılmamalıdır.

### 4.2 Clipping, duyarlılık ve sigma

Kod, birleştirilmiş katsayı+bias deltası için

`u_clipped = u · min(1, C / ||u||₂)`, `C=1.0`

uyguluyor. Replacement adjacency altında, her iki clipped vektörün normu en çok C olduğundan kodun kullandığı L2 hassasiyet üst sınırı `Δ₂=2C=2.0`. Bu sınır ve komşuluk, istemci başına tüm yerel eğitim kümesinin bir başkasıyla değiştirilmesi varsayımına dayanır; record-level adjacency değildir.

`analytic_gaussian_delta` ve `calibrate_analytic_gaussian_sigma` ideal analitik Gaussian tradeoff'u çözüyor. Beş round için `ε_r=ε/5`, `δ_r=10⁻⁵/5=2×10⁻⁶` alınmış; her update koordinatına ortalaması 0, standart sapması σ Gaussian noise ekleniyor. Üç-seed artefaktındaki round mekanizma değerleri bütün seed'lerde aynı:

| Hedef toplam ε | Round ε | Round δ | Δ₂ | Koordinat başına σ | Gürültü çarpanı σ/Δ₂ |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.1 | 2×10⁻⁶ | 2.0 | 69.3889 | 34.6945 |
| 1 | 0.2 | 2×10⁻⁶ | 2.0 | 36.4184 | 18.2092 |
| 2 | 0.4 | 2×10⁻⁶ | 2.0 | 19.0984 | 9.5492 |
| 5 | 1.0 | 2×10⁻⁶ | 2.0 | 8.1612 | 4.0806 |

Bu sayılar kod ve kaydedilmiş `public_accounting` alanlarıyla doğrulanmıştır. σ, toplam update boyutuna kıyasla çok büyük olabilir; E5 raporu gürültü altında bazı koşullarda sınıf tahmini çökmesi gözlendiğini kaydeder. Bu, utility sonucu hakkında bulgudur; tek başına gizlilik kanıtı değildir.

### 4.3 Epsilon/delta ve bileşim

Epsilon konfigürasyondan/koşuldan hedef olarak alınır. Kod, analitik Gaussian kalibratörüyle sigma'yı hedef ε, δ ve Δ₂'ye göre hesaplar; gerçekleşen veri çıktısından epsilon hesaplamaz. Her istemci tüm beş round'da katıldığı için client subsampling veya amplification yoktur. Uygulama, her **sabit istemci** için beş ardışık update mekanizmasını basic composition ile birleştirip toplam hedef `(ε, 10⁻⁵)` olarak beyan eder; istemci sayısını bu client-level replacement tanımında ε'ya çarpmıyor.

Bu muhasebe, ideal mekanizmanın varsayımları altında istemci başına update transcript'ine yöneliktir. Üç istemcinin bütün verilerini aynı anda koruyan farklı bir adjacency tanımı, kayıt düzeyinde DP, preprocessing veya tüm uygulama çıktıları için otomatik olarak aynı iddiayı vermez. Muhasebe RDP/moments accountant veya örnekleme amplification kullanmıyor; temel bileşim açık ve basit bir tercih.

### 4.4 Gizlilik birimi ve tehdit modeli

| Başlık | Karar | Kanıt ve sınır |
|---|---|---|
| Record-level privacy | **NOT IMPLEMENTED** | Clipping örnek gradyanlarına değil, istemci model deltasına uygulanıyor. |
| Client-level adjacency tanımı | **PARTIAL** | Artefakt ve kod, tek sabit istemcinin bütün local training dataset'i için replacement adjacency varsayıyor. Bu tanım bir DP tasarım hedefidir; sistemin bütün giriş/çıktı akışıyla aynı şey değildir. |
| Update-level perturbation | **PASS (mekanizma davranışı)** | Her client update delta clipping sonrası Gaussian gürültü alıyor. Bu, privacy unit etiketi değil, korunan mesaj mekanizmasının adıdır. |
| Komşuluk/sensitivity | **PARTIAL** | Kod `Δ₂=2C` hesaplıyor ve testler sayısal kalibrasyonu kontrol ediyor. İstemci yerel veri sınırının gerçek dağıtımda korunması ve komşu yürütme varsayımları bağımsız sistem doğrulamasına tabi değil. |
| Gürültü sampler'ı | **PARTIAL** | Son E5 çoklu-seed koşuları OS-backed `SystemRandom` kullanıyor; erken pilot `simulation` RNG kullanmış. Gaussian transform'un sonlu hassasiyet/uygulama ayrıntısı bağımsız DP uygulama denetiminden geçmemiş. |
| Round composition | **PARTIAL** | ε/5 ve δ/5, beş ardışık round ve tüm istemcilerin katılımı kodda açık. Bütün veri yaşam döngüsüne ilişkin accountant değil. |
| Sampling amplification | **NOT USED** | Her client her round katılır; amplification iddiası yok. |
| Threat model | **PARTIAL** | Rapor, sunucunun her yüklemeyi gördüğünü; client kodu/noise üretiminin güvenildiğini varsayıyor. Kötü niyetli/ele geçirilmiş client, side-channel, client-data collusion ve metadata kapsam dışı. |
| Secure aggregation | **NOT IMPLEMENTED** | Sunucu istemci başına ayrı gürültülü update'i görebiliyor. Client delta'ları server'a gitmeden noised olduğundan secure aggregation bu mekanizmanın varsayımı değil; ek saklama mekanizması olarak mevcut değil. |
| Gerçek istemci/process izolasyonu | **NOT IMPLEMENTED** | Testte client round'larının aynı `os.getpid()` altında çalıştığı doğrulanmış. Tek süreç simülasyonu ham dizilere aynı süreçte erişim olanağını kaldırmıyor. |
| Preprocessing, validation/test ve metadata için uçtan uca DP | **NOT IMPLEMENTED** | Sonuç raporu bunları açıkça accountant kapsamı dışında sayıyor. |

Önemli niteleme: Secure aggregation olmaması, ideal client-side DP update transcript'i için matematiksel olarak tek başına DP'yi imkânsız kılmaz; her update sunucuya ulaşmadan noised olur. Buna karşın secure aggregation **uygulanmış değildir** ve aynı süreçte istemci/server sınırı gerçek bir izolasyon değildir. Bu nedenle E5, güvenli dağıtık sistem veya uçtan uca gizlilik kanıtı sayılmaz.

### 4.5 Formal DP kararı

**Formal DP garantisi: sistem için YOK; ideal analitik mekanizmanın tarif edilen update transcript'i için koşullu hedef muhasebesi VAR.** Kaydedilen ε, δ değerleri bu mekanizma varsayımları altında kalibre edilmiş hedeflerdir; tüm QFL_IDS uygulaması için formal garanti veya bağımsız uygulama sertifikası değildir. Kod düzeyinde client-level mekanizma taslağı ve matematiksel muhasebe bulunduğu için “DP hiç uygulanmamış” demek de doğru değildir. Daha doğru ifade: *client-update clipping ve analitik Gaussian noise, belirtilen istemci replacement adjacency ve beş-round basic composition varsayımları için hedeflenmiştir; implementation-level ve end-to-end DP iddiası yapılmamaktadır.*

## 5. E5 makale iddiaları ve kanıt tablosu

| Makale iddiası | İlgili kod | Tarihî deney kanıtı | Formal DP kanıtı | Clean doğrulama | Karar |
|---|---|---|---|---|---|
| E5'te client update clipping ve Gaussian perturbation uygulanmıştır | `src/federation.py`; E5 multiseed/audit scriptleri | Epsilon koşullarının mekanizma logları/JSON accounting alanları | İdeal Gaussian için hedef kalibrasyon; bağımsız sampler uygulama denetimi yok | Yok | **PARTIALLY_SUPPORTED**: mekanizma uygulanması destekli, sistem garantisi değil |
| DP-SGD kullanılmıştır | E5 kod yolu | Per-example DP-SGD kanıtı yok | Yok | Yok | **UNSUPPORTED**: terim kullanılmamalı; bu client model-delta mekanizmasıdır |
| `ε∈{0.5,1,2,5}`, `δ=10⁻⁵` formal sistem garantisidir | `privatize_client_model_delta`, manifest | Hedef sigma kalibrasyonu ve 3-seed utility sonuçları | Yalnız stated assumptions altında fixed client's update transcript target; full implementation proof yok | Yok | **UNSUPPORTED** biçiminde tam sistem iddiası; yalnızca ε-target/accounting olarak raporla |
| Privacy budget tüm round'ları dikkate alır | `federation.py`: `ε/rounds`, `δ/rounds`; basic composition | Beş round, her client katılıyor | Client başına temel bileşim açık; diğer çıktılar kapsam dışı | Yok | **PARTIALLY_SUPPORTED**: yalnız update transcript'i için |
| E5 privacy–utility trade-off ölçer | E5 script ve results JSON | Üç seed'de paired DP-on Macro-F1 farkı negatiftir; ε ilişkisi monoton değil | Utility ölçümü DP kanıtından ayrıdır | Yok | **SUPPORTED (tarihî koşu için)**; clean doğrulama yok |
| “Privacy-preserving” tam QFL_IDS sistem özelliğidir | Proje isim/abstract ve federation kodu | Tek süreç federasyon simülasyonu; istemci güncellemeleri noised E5 kolları | Uçtan uca kapsam kanıtı yok | Yok | **UNSUPPORTED / claim must be narrowed** |
| Secure aggregation var | Server upload / aggregation yolu | Server her client update'ini ayrı görür | Uygulanmamış | Yok | **UNSUPPORTED**; metin açıkça “yok” demeli |
| Privacy leakage ölçülmüştür veya yokluğu kanıtlanmıştır | Kayıtlı metric ve audit çıktıları | Membership inference/reconstruction saldırı değerlendirmesi yok | Yok | Yok | **UNSUPPORTED**; “leakage yok” denmemeli |
| DP validation, checkpoint, test/metrics, preprocessing ve metadata'yı korur | E5 report/privacy scope | Bunlar E5 manifestinde `out_of_scope` | Bu çıktılar accountant kapsamı dışında beyan edilmiş | Yok | **UNSUPPORTED** |
| OS RNG kullanımı formal DP'yi kanıtlar | `secrets.SystemRandom` secure path | Son multiseed/audit koşuları secure mode; erken pilot simulation mode | Sampler dağılımı/sonlu hassasiyet bağımsız denetlenmemiş | Yok | **UNSUPPORTED**; RNG kaynağı gerekli ama yeterli kanıt değil |

Makaledeki mevcut §2.5, §5.5 ve §6.4 dili; privacy-scope sınırını, server'ın ayrı update'leri gördüğünü ve uçtan uca garanti olmadığını belirtmesi bakımından temkinlidir. Yine de “DP-on”, “ε” ve RQ3 terminolojisinin ilk kullanımında **target client-update accounting** olduğu, DP-SGD veya formal whole-system guarantee anlamına gelmediği açıkça yazılmalıdır. Proje başlığı/metadata'sındaki genel “privacy-preserving” ifadesi E5 bulgularından daha kapsamlı anlaşılabiliyorsa, makale içinde açık niteleme yapılmalıdır.

## 6. E5 gereklilik kararı

### Karar: **B — REQUIRED WITH NARROWED CLAIMS**

E5, makalenin RQ3'ü ve §5.5 privacy–utility tablosu için deneysel bir iddiadır; tarihî sonucu clean validation olarak kullanılamaz. Güncel code path gerçek bir update clipping/noise mekanizması içerdiğinden, daraltılmış utility sorusuna clean veri üzerinde anlamlı yanıt verilebilir. Ancak E5'i “QFL_IDS uçtan uca DP sağlar mı?” sorusunu yanıtlayan bir deney gibi çalıştırmak uygun değildir.

Önerilen araştırma sorusu:

> **Belirli bir istemci model-güncellemesi L2 clipping ve analitik Gaussian perturbation protokolünde, noise-budget hedefi değiştikçe federatif IDS utility'si nasıl değişir?**

Sonuçlar ε'yı **hedef muhasebe parametresi** olarak etiketlemeli; utility grafiği veya tablosu formal implementation-level DP kanıtı olarak sunulmamalıdır.

## 7. Önerilen clean E5 protokolü

### 7.1 Veri ve eşleştirme

- Clean rare-class artifact'leri ve seed'ler: 42, 123, 2026; her biri 600 train / 1.000 validation / 5.000 test; sabit dokuz sınıf ve train-only PCA4.
- Non-IID koşulu: alpha=1.0, class-wise Dirichlet partition. E3 clean alpha=1 koşuları bu temiz veri/provenance için en yakın referanstır. E2 IID partition farklıdır; E2 sonuçları E5 DP-off sonucu olarak kullanılamaz.
- Her seed için tek, deterministik client partition; tüm E5 koşulları aynı partition'ı kullanmalı. Üç istemci tüm beş round'da katılmalı.
- Uniform averaging, sabit 4-qubit kernel, rank16 synthetic Nyström map, optimizer/loss, initialization ve round/local-epoch bütçesi sabit tutulmalı. E3'ün `fed_sample`/`fed_class_noise` test sonuçları E5 uniform arm yerine geçmez.
- E3 veri, preprocessing, partition ve kernel-map artifact'leri yalnızca fingerprint'leri E5 planı için birebir doğrulanırsa read-only girdi olarak yeniden kullanılabilir. E3 model sonuçları yeniden kullanılmamalı. Tarihî E5 map/split sonuçları temiz çıktıyla karıştırılmamalı.

### 7.2 Değişkeni izole eden koşullar ve minimum koşu sayısı

Tarihî üç-seed çalışmada `dp_off` unclipped/no-noise, DP arms clipped+noise olduğundan clipping ile noise ortak değişmiştir. Clean doğrulamada bunu düzeltmek için her seed'de:

1. **Raw reference:** clipping off, noise off.
2. **Clip-only control:** C=1 clipping on, noise off.
3. **Noise arms:** C=1 clipping on, analytic Gaussian noise on; ε-target = 0.5, 1, 2, 5.

Önerilen minimum: **6 kol × 3 seed = 18 training fits**. Bu, gürültünün clip-only kontrolüne göre fayda etkisini ve clipping-only kolunun raw baseline'dan farkını ayırır. Mevcut tarihî paper tablosuyla raw `dp_off` karşılaştırması da korunur.

Bu 18 koşu, her seed×epsilon için yalnız bir OS-backed noise draw içerir. Bu nedenle seed ortalaması veri seed'i ile mekanizma rastgeleliğini birbirinden ayırmaz. Gürültü kaynaklı değişkenliği ayrıca ölçmek istenirse, her noisy epsilon×seed için önceden belirlenmiş en az üç bağımsız RNG tekrarına ihtiyaç olur: `3 seed × (2 no-noise control + 4 epsilon × 3 noise draws) = 42 fits`. Bu genişletme minimum makale tekrarı değil, noise-draw varyansı için ek doğrulamadır.

### 7.3 Raporlanacak alanlar

Fixed-9 Macro-F1, Balanced Accuracy, Accuracy, Weighted-F1; sınıf bazlı Precision/Recall/F1 ve confusion matrix; validation-selected round ve round validation metrics; clipping norm/etkin clipping sayıları (yalnızca dar erişimli audit, yayımlanan artifact'te gerekmedikçe); epsilon/delta target, round target ve sigma; update-norm tanıları için erişim kontrollü saklama; runtime, payload communication bytes (gerçek ağ ölçümü değil); checkpoint hash/state hash ve config/data/partition/landmark/map fingerprint'leri. DDoS, DoS, Mirai, Web, BruteForce ve Malware recall ayrıca incelenmeli. Test ancak validation ile checkpoint sabitlendikten sonra kullanılmalı.

## 8. E2/E3 referanslarının kullanılabilirliği

| Kaynak | Yeniden kullanılabilecek öğe | E5 zero-noise sonucu olarak doğrudan kullanım |
|---|---|---|
| E2 clean | Aynı rare clean split/preprocessing ihtimali; exact NPZ/config hash doğrulanabilir | **Hayır.** E2 IID partition ve federatif aggregation yöntemi E5 uniform alpha-1 Dirichlet protokolü ile eşleşmiyor; ayrıca E5'in aynı kernel/landmark/init ve selection akışı gerekir. |
| E3 clean alpha=1 | Seed bazında clean split/preprocessing; Dirichlet partition ve bazı kernel/Nyström provenance girdileri, birebir fingerprint eşleşmesiyle yeniden kullanılabilir | **Hayır.** E3 `fed_sample` veya `fed_class_noise` sonuçları uniform aggregation değildir; E5 koşu/initialization/training stream'iyle tam kanıtlı eşleşme bulunmuyor. DP-off E5 arm yeniden eğitilmelidir. |
| Tarihî E5 `dp_off` | E5 tarihî karşılaştırma tablosu ve mekanizma tarihi | **Hayır.** Kaynak split/map eski E4 arşividir, clean veri değil. |

Bir preprocessing veya map dosyası yeniden kullanım için uygun olsa dahi, farklı split/partition/aggregation/optimizer/run düzeninden gelen **model sonucunun** zero-noise E5 referansı gibi kullanılmasına izin vermez.

## 9. Test, risk ve readiness

| Konu | Durum | Gerekçe |
|---|---|---|
| Gaussian calibration / clipping / basic composition kodu | **PASS (kod testi kapsamı içinde)** | `tests/test_core.py` analitik Gaussian hedefi, ortak L2 clipping, C ve beş round grid'i test ediyor. Bu testler formal deployment guarantee değildir. |
| RNG ve metadata sınırı | **PARTIAL** | Secure path `SystemRandom` kullanıyor; deterministic simulation path da var. Secure-RNG audit çıktıları noise seed ve preclip norm yazmıyor; erken diagnostic çıktısı bunları içeriyor. |
| Formal DP implementation | **PARTIAL / NOT CERTIFIED** | Matematiksel ideal mekanizma hedefi mevcut; örnekleyici sonlu hassasiyeti, yürütme sınırı ve tüm releases bağımsızca denetlenmemiş. |
| Clean E5 artifact/config/runner | **NOT READY** | E5 runner mevcut split'i eski E4 artifacts'tan yükler ve sabit tarihî output/ACL tasarımına bağlıdır; clean allowlist, seed-specific provenance ve fail-closed E5 run setup yok. |
| E1–E3 clean sonuçlarıyla koşul eşleştirmesi | **PARTIAL** | Veri/preprocessing/map bileşenleri uygun provenance ile yeniden kullanılabilir; gerekli E5 uniform aggregation ve clipping-control model sonuçları mevcut değil. |
| Eğitim/dry-run | **NOT RUN** | Kullanıcı talimatı gereği bu kapsam kararında çalıştırılmadı. |

### Bilimsel riskler ve sınırlamalar

- Rare-class quota örneklemi doğal CICIoT2023 saldırı prevalansı değildir; üç seed aynı kaynak havuzundan üretilmiştir, bağımsız veri kümeleri değildir.
- OS-backed noise aynı data seed ile tekrar üretilebilir gürültü vermez; tek draw/seed, data-seed ve RNG variation'ını ayırmaz.
- DP-on koşullarında clipping ve noise beraber uygulanmış; üç-seed DP-off baseline clipping kapalıdır. Pilot seed42'de clip-only ile raw performance aynıydı, ancak bu sonucu diğer seed'lere genellemek mümkün değildir.
- Update clipping'in C=1'e göre tanı pilotunda sık sık etkinleşmediği ve gürültünün update ölçeğine göre büyük olabildiği raporlanmıştır; clean yeniden doğrulamada normların dağılımı ölçülmeli, fakat bu mekanizma değişikliği gerekçesiyle protokol sessizce değiştirilmemelidir.
- Tek Python süreci client/server ayrımını ve güvenilir data locality'yi sağlamaz. E5 çıktılarındaki ACL, secure aggregation veya DP yerine geçmez.
- Validation/test metricleri ve checkpoint/metadata yayınları E5'in tanımlı privacy scope'u dışında tutulmuştur. Privacy-sensitive validation/test'i koruma iddiası ayrıca tasarlanıp muhasebeleştirilmelidir.
- E5 yalnızca fayda kaybını ölçer; membership inference, reconstruction, poisoning veya leakage attack testi değildir.
- Makaledeki “privacy-preserving” ifadesi tüm uygulama özelliği gibi okunmamalı; iddia update-only ve koşullu muhasebeyle sınırlandırılmalıdır.

## 10. PASS / PARTIAL / FAIL özeti

| Sonuç | Sayı | Kapsam |
|---|---:|---|
| PASS | 2 | Update clipping/Gaussian kod yolu var; hedef sigma ve basic-composition aritmetiği test ediliyor. |
| PARTIAL | 6 | Client-level adjacency/sensitivity, accountant kapsamı, secure RNG uygulama doğrulaması, threat model, historical utility, clean yeniden kullanılabilir girdiler. |
| FAIL / UNSUPPORTED | 5 | DP-SGD, record-level DP, secure aggregation, end-to-end DP, leakage yokluğu/ölçümü iddiaları. |
| NOT IMPLEMENTED | 4 | Örnek-level mechanism, secure aggregation, gerçek process isolation, tüm outputs/preprocessing için muhasebe. |
| NOT READY | 1 | Clean E5 run readiness. |

Bu sınıflandırmalar farklı kapsam maddelerini sayar; kategoriler bir arada bulunan mekanizma özelliklerini ve eksikleri gösterir, tek bir “güvenlik puanı” değildir.

## 11. Makalede daraltılması gereken ifadeler

1. “DP-SGD” kullanılmamalı; yerine **client model-update clipping + Gaussian perturbation** denmeli.
2. Epsilon tablo başlığı/annotation'ı **target client-update accounting parameter** olduğunu belirtmeli; formal uygulama garantisi olarak adlandırılmamalı.
3. Client-level privacy, sadece tek istemcinin tüm local training dataset'i için replacement adjacency ve beş round transcript'i bağlamında anlatılmalı. Record-level veya tüm istemcilerin müşterek veri koruması iddiasına genişletilmemeli.
4. “Privacy-preserving” genel ifade olarak kullanıldığında tek-süreç simülasyon, no secure aggregation, output metadata scope ve client trust varsayımı aynı bağlamda açıklanmalı.
5. Privacy leakage veya attack resistance ölçülmüş gibi yazılmamalı.
6. Utility sonuçları `historical`, clean doğrulama yapılana kadar; bunlar temiz E1–E3 sonuçlarıyla birleştirilmemeli.

## 12. Sonuç ve sonraki uygulanabilir adım

**E5 gerekliliği:** **B — REQUIRED WITH NARROWED CLAIMS**, eğer makalede E5 utility tablosu ve RQ3 tutulacaksa.  
**E5 clean çalıştırma hazırlığı:** **NOT READY**.  
**Formal end-to-end DP:** **Yok.**  
**İdeal Gaussian mekanizma için client-level update transcript hedef muhasebesi:** **Kodda var; uygulama düzeyi formal garanti olarak bağımsız doğrulanmış değil.**

Önerilen tek sonraki adım, eğitim kodu geliştirmek değil, E5'in kapsamını/protokolünü onaylayıp 18-fit clean matrisini (raw DP-off, clip-only ve dört clip+noise hedefi × üç seed) sabitleyen bir E5 preflight görevi hazırlamaktır. Bu aşama tamamlanmadan clean runner yazılmamalı veya eğitim başlatılmamalıdır. Daha güçlü implementation-level privacy iddiası istenirse, Gaussian sampler ve client boundary için ayrı uzman/bağımsız doğrulama gerekecektir; E5 utility yeniden çalıştırması tek başına bunu sağlayamaz.

---

## Kaynak dosyaları

- `scripts/run_e5_dp_pilot.py`
- `scripts/run_e5_dp_multiseed_utility.py`
- `scripts/run_e5_dp_security_audit.py`
- `src/federation.py` (`analytic_gaussian_delta`, `calibrate_analytic_gaussian_sigma`, `clip_joint_client_model_delta`, `privatize_client_model_delta`, `FedQKSVMClient.local_round`, `run_federated_experiment` metadata)
- `configs/privacy_dp.yaml`
- `tests/test_core.py` (`TestAnalyticGaussianPrivacy` ve ilgili DP testleri)
- `tests/test_privacy_reproducibility.py`
- `results/e5_dp_multiseed_utility_20261021/results.json`
- `results/e5_dp_multiseed_utility_20261021/REPORT.md`
- `results/e5_dp_multiseed_utility_20261021/PRIVACY_POLICY.md`
- `results/e5_dp_mechanism_diagnostic_seed42_alpha1_20261020/REPORT.md`
- `results/e5_dp_security_audit_seed42_alpha1_20261021/results.json`
- `PAPER/QFL_IDS_SUBMISSION_FINAL.md` (§2.5, §5.5, §6.4, RQ3, Table 13)
- `E2_CLEAN_RARE_THREE_SEED_COMPARISON.md`
- `E3_CLEAN_NONIID_THREE_SEED_FOUR_ALPHA_RESULTS_REPORT.md`
- `E4_CLEAN_AGGREGATION_READINESS_REPORT.md`
