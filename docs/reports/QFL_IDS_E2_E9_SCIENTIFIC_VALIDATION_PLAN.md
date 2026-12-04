# QFL_IDS — E2 bilimsel değerlendirme ve E3–E9 doğrulama planı

**Tarih:** 29 Ekim 2026  
**Kapsam:** Salt okunur bilimsel değerlendirme. Deney başlatılmadı; kod, config, sonuç ve makale değiştirilmedi.

## 1. E1–E2 clean sonuçları

E1 Rare-Class clean seed 42/123/2026 ve E1 Natural clean seed 42 tamamlandı. Natural ve quota ile Rare-Class protokolleri farklı dağılımlardır. Natural seed42’de Web/BruteForce train-validation desteği sıfır (test sırasıyla 3 ve 1), Malware tüm splitlerde sıfırdır; nadir sınıflar için genelleme iddiası desteklenmez. E1 Rare üç seed’i aynı kaynak havuzundan örnekler; bağımsız veri kümeleri/olay tekrarları değildir.

E2 Rare-Class seed42 Attempt02 tamamlandı. Clean splitler, E1 preprocessing, client partition, landmark ve Nyström dönüşümü eşleşmiş; split overlap sıfır doğrulanmıştır.

| E2 yöntem | Accuracy | Balanced Accuracy | Fixed-9 Macro-F1 |
|---|---:|---:|---:|
| Federatif Nyström fed_sample | 0.133400 | 0.230625 | 0.094912 |
| Federatif Nyström fed_class_noise | 0.133200 | 0.230368 | 0.094484 |
| Merkezi Nyström SVC | 0.155200 | 0.267171 | 0.146199 |

Bu clean E2 sonucu tek seed’i kapsar.

## 2. E2 düşük performans değerlendirmesi

### Confusion matrix bulguları

Federatif kollarda DDoS’un 2,825 test örneğinin 15’i doğru sınıflandı (Recall 0.00531); 2,753–2,754 örnek DoS diye tahmin edildi. Tahminlerin 3,559–3,561’i DoS sınıfına yığıldı. DoS’un 501 örneğinin 494’ü doğru (Recall 0.986). Bu yüksek Recall tek başına iyi ayrım anlamına gelmez. Merkezî model DDoS’ta 13/2,825; DoS’ta 500/501 doğru tahmin yaptı.

Federatif Malware Recall 1/88=0.01136, merkezî Nyström Recall 8/88=0.09091’dir. Web Recall federatifte 0.06697/0.06467, merkezîde 0.27714’tür. Malware, Benign ve BruteForce eğitim desteği yalnızca 10’ar örnektir; sınıf sonuçları genellenemez.

Confusion matrix DDoS–DoS karışmasını doğrular, nedenini değil. Dengesizlik/sınıf örtüşmesi, 4 boyutlu PCA temsili, Nyström rank16, kernel subsample64, sınıf ağırlıkları, SGD ve beş turluk optimizer bütçesi olası etkendir; ancak E2 bunları kontrollü tek-faktör ablasyonla ayırmadı. Bunların hiçbiri doğrulanmış sebep diye sunulmamalıdır.

Merkezî kontrol precomputed Nyström kernel üzerinde SVC; federatif modeller Nyström özelliklerinde yerel Crammer–Singer squared-hinge/regularization güncellemelerini SGD ile yapıyor. Amaç ve optimizasyon yöntemi farklıdır; fark yalnız federasyona bağlanamaz. Validation Macro-F1 beşinci turda fed_sample için 0.087671, fed_class_noise için 0.092186 ile en yüksek oldu. Bu, verilen bütçenin yeterli olduğunu veya daha fazla turun faydalı olacağını kanıtlamaz.

Federatif test Macro-F1 farkı fed_sample lehine 0.000427, BA farkı 0.000257’dir. Örnek sayısı ve kalite ağırlıkları birbirine yakındır; bu farkın küçük oluşunu açıklayabilir ama nedenini kanıtlamaz. Quantum noise kapalıdır; fed_class_noise adı gürültü ölçümü değildir.

E2’de effective rank, kernel spektrumu, target alignment, sınıf benzerliği veya exact-kernel/Nyström approximation error raporlanmadı. Landmark/transform hash’leri temsil eşleşmesini doğrular; temsil kalitesini ölçmez. Düşük skoru kernel rank’ine bağlamak desteklenmiyor.

## 3. Checkpoint ve tekrar üretilebilirlik

Checkpoint validation fixed-9 Macro-F1, eşitlikte BA, sonra erken tur kuralıyla seçilmiş; kod bellekteki en iyi state’i test öncesinde geri yüklüyor. Manifest seçilen turun 5 olduğunu kaydediyor; test seçime dahil edilmemiştir.

Diskte yalnız round 2 ve 4 checkpoint dosyaları vardır. Fonksiyon checkpoint_every=2 varsayılanını kullanmış; config sıklığı çağrıya aktarılmamış. Seçilen round 5 bellekte test edilse de kalıcı model dosyası yoktur. Bu metrikleri otomatik olarak geçersiz kılmaz; seçilmiş modeli bağımsız yeniden değerlendirmeyi ve artifact izlenebilirliğini kısıtlar.

Gelecek koşular için minimum düzeltme: en iyi validation state’i seçildiği anda run’a özel checkpoint’e kaydet; checkpoint SHA-256, tur, config/data/partition/landmark hash’lerini ve seçim metriklerini manifestle; final testin aynı dosyadan yapıldığını doğrula. Bu aşamada kod değişmedi.

## 4. E2 diğer seed’ler

Makale E2’yi üç seed ortalamasıyla sunduğundan, temiz veriyle bu iddiayı doğrulamak için seed123 ve 2026 zorunludur. Her seed’de aynı split/partition/landmark/başlangıç karşılaştırması korunmalı; clean üç seed özeti ayrı hesaplanmalıdır. Eksik sonuç tahmin edilmemelidir.

Attempt02 süresi 126.38 saniye. İki ek koşunun kaba ham çalışma tabanı yaklaşık 4.2 dakika olabilir; bu ETA garantisi değildir, preflight, kernel değişkenliği, sistem yükü ve raporlama dahil değildir.

E1 Natural ek seedleri, doğal prior sonuçlarını seed-genel genelleme olarak sunulacaksa faydalıdır; mevcut tek seed ve düşük/sıfır destekler sınıf genellemesini zaten sınırlıyor.

## 5. E3–E9 inceleme ve öncelik

Tarihî kayıtlar vardır; hiçbiri clean doğrulama değildir. Öncelikler makaledeki ilgili iddia korunacaksa yeniden çalıştırma gereğini gösterir.

| Deney | Tarihî soru/bulgu ve makale bağı | Clean durumu | Öncelik | Minimum gereksinim ve kaba maliyet |
|---|---|---|---|---|
| E3 | Dirichlet α=.1/.5/1/10, FedAvg–quality, 3 seed/JSD. Quality weighting tutarlı üstün değil; α=.5 kazanımı seed42 etkili. Makale §5.3. | Clean yok. | **A — ZORUNLU**; Non-IID iddiası korunacaksa. | 3 seed×4 α×2 yöntem; eşleşmiş splitler, alpha’ya göre yalnız partition. 0.5–2 saat kaba planlama. |
| E4 | FedAvg, quality, uniform, FedProx, coordinate median; α=.1/1. Uniform tutarsız; FedProx küçük; median bazı koşulda collapse. Makale §5.4. | Clean yok; Byzantine saldırı yok. | **B — KOŞULLU**; yöntem kıyasları tutulacaksa. | 30 kol; FedProx hedef değiştirir, μ validation’da seçilir. 1–3 saat. |
| E5 | Uniform aggregation, DP-off ve ε=.5/1/2/5; 3 seed. DP utility düşürdü, epsilon sırası monoton değil. Makale §5.5. | Yalnız historical update-utility; end-to-end DP değil. | **B — KOŞULLU**; utility eğrisi tutulacaksa. | 15 kol; RNG/accountant ve kapsam denetimi. OS RNG aynı gürültüyü tekrar vermez. 0.7–1.5 saat. |
| E6 | Merkezî Nyström SVC, analytic readout bit-flip p=0,.001,.01,.05,.1; validation C seçimi, 3 seed. Makale §5.6. | Clean yok; gerçek cihaz değil. | **B — KOŞULLU**; readout sonuçları tutulacaksa. | Merkezî noisy-kernel cache/provenance; yaklaşık 1–3 saat. |
| E7 | Epoch heterogeneity/partial participation; budget-matched kontroller; 3 seed. Heterojen compute tutarlı üstün değil, partial katılım payload’ı azaltmış. Makale §5.7. | Tarihî tek süreç simülasyonu. | **C — ERTELENEBİLİR**; ikincil simülasyon bulgusuysa. | Katılım takvimi ve aktif client weights sabitlenmeli; 0.5–1.5 saat. |
| E8 | Client K=3/5/8 ve train N=600/1200/2400, full/step-matched. Payload artıyor, utility monoton değil. Makale §5.8. | Tarihî sequential simulation; clean yok. | **B — KOŞULLU**; scaling tablosu tutulacaksa. | E8-A’da veri sabit, E8-B’de nested train/train-only fit; 1.5–4 saat. Fiziksel ağ iddiasına uygun değil. |
| E9 | FedAvg vs sample×quality^0.5, 3 seed. Fark küçük/değişken; tutarlı üstünlük yok. Makale §5.9. | Clean ablation yok. | **B — KOŞULLU**; bu özel ablation tutulacaksa. | 3 seed×2 kol, eşleşmiş partition/map/init; 15–40 dakika. |

Kategori sayısı: **A=1 (E3), B=5 (E4/E5/E6/E8/E9), C=1 (E7), D=0.** E2 ek seedleri bu sayımdan ayrıdır. D=0, tüm iddialar uygun demek değildir: uçtan uca DP, fiziksel kuantum donanımı ve gerçek ağ/edge performansı mevcut deney tasarımlarından çıkmaz; iddialar daraltılmalı veya çıkarılmalıdır.

Süre aralıkları kaba planlamadır, doğrulanmış tahmin değildir. E2 tek koşu 126.38 saniye sürdü; seed, kernel zamanı, sistem yükü, preflight ve raporlama süreyi değiştirir.

## 6. Makale iddialarının kanıt durumu

| Makale iddiası | Durum | Gerekçe |
|---|---|---|
| E1 Rare-Class karşılaştırması | Clean üç seed ile bu protokol kapsamında doğrulandı | Olay düzeyinde bağımsızlık kanıtı yok. |
| E1 Natural | Clean seed42 doğrulandı, genelleme doğrulanmadı | Tek seed; bazı sınıfların desteği çok düşük/sıfır. |
| E2 merkezi/federatif ve aggregation | Clean tek seed ile kısmen doğrulandı | Clean üç-seed iddiası için seed123/2026 eksik. |
| E3, E4, E5, E6, E7, E8, E9 özgül bulguları | Yalnız historical sonuçlarla destekli | Clean yeniden doğrulama yok. |
| Quantum advantage / tutarlı quality üstünlüğü | Desteklenmiyor | Deneyler kanıt sunmuyor. |
| Uçtan uca formal DP / secure aggregation | Desteklenmiyor | E5 accountant tüm akışı kapsamıyor; secure aggregation yok. |
| Gerçek kuantum donanımı/ağ/edge performansı | Desteklenmiyor | E6–E8 simülasyonlarıdır. |

Makale bu aşamada değiştirilmedi. E3–E9 historical sonuçları clean doğrulama gibi gösterilmemeli; iddialar daraltılmalı veya clean çalışma tamamlanana kadar historical/exploratory olarak etiketlenmelidir.

## 7. Minimum deney listesi

1. **E2 clean seed123 ve 2026:** Makaledeki üç-seed E2 iddiasının clean karşılığı için gerekli.
2. **E3 clean, 3 seed×4 alpha:** Non-IID iddiası korunacaksa zorunlu.
3. **E4/E5/E6/E8/E9:** Yalnız kendi tabloları ve bilimsel iddiaları tutulacaksa clean tekrar; aksi halde kapsamı daralt veya historical diye sınırla.
4. **E7:** İkincil simülasyon bulgusuysa ertelenebilir.
5. **E1 Natural ek seed:** Natural prior için çok-seed genellemesi yapılacaksa faydalı/zorunlu; düşük sınıf desteği sınırlaması sürer.

Seed numarası aynı olsa da aynı fiziksel olayları veya bağımsız tekrarları garanti etmez. Her seed içinde tüm kollar aynı split/partition/preprocessing/map/initialization kullanmalı; test yalnız seçim sabitlendikten sonra değerlendirilmelidir.

## 8. Hızlandırılmış çalışma planı

Tek genel runner uygun değildir. E3 partition alpha’sını; E4 FedProx yerel objective’i; E5 privacy/RNG/accountant’ı; E6 merkezî noisy-kernel SVC’yi; E7 epoch/katılımı; E8 client veya train boyutu ve preprocessing fit setini; E9 quality-weight bileşenini değiştirir. Ortak preflight/orchestration olabilir, ancak deney başına allowlist ve çalışma mantığı gerekir.

Ortak preflight’ta bir kez doğrulanması gerekenler: clean NPZ/source/config fingerprint’leri; sample identity ve split overlap; sınıf sırası/destek; fixed-9 Macro-F1, BA, zero_division ve NR tanımı; train-only scaler/PCA; testten bağımsız landmark ve model seçimi; boş output ve eski cache fail-closed; seed/run başına partition, transform ve checkpoint hash’leri. Validation seçim için, test yalnız final değerlendirme için kullanılmalıdır. Farklı veri prior, optimizer, budget ve noise koşullarından doğrudan sıralama çıkarılmamalıdır.

## 9. Bilimsel sınırlamalar

- Content hash split tekrarını saptar; kalıcı event ID yokluğu olay bağımsızlığını kanıtlamayı engeller.
- Rare-Class quota doğal dağılımı temsil etmez; E1 Natural nadir sınıfları destek bakımından yetersiz bırakır.
- Üç seed sınırlıdır ve aynı kaynak havuzundandır.
- Merkezî SVC ve federatif SGD farklı hedef/optimizer kullanır.
- E2’de kernel rank/alignment/approximation error ölçülmemiştir.
- E5 accountant dışında preprocessing, landmark, validation, test ve metadata bulunur; secure aggregation yoktur.
- E6 readout bit-flip simülasyonudur. E7/E8 sequential yazılım simülasyonudur.
- E2 seçilmiş 5. tur checkpoint’i kalıcı kaydedilmemiştir.

## 10. Sonraki tek somut adım

E2 clean seed123 ve 2026 için **model eğitimi başlatmayan readiness/preflight** yap. Seçilmiş validation checkpoint’ini kalıcı saklama gereksinimini bu kapıda değerlendir; Attempt02 dosyalarına dokunma. Bu seedler tamamlanmadan historical E2 üç-seed ortalamasını clean veriyle doğrulanmış sayma.

### İncelenen kaynak kapsamı

E1 Rare/Natural clean raporları ve run klasörleri; E2 Attempt02 raporu, manifest ve sonuçları; E2 preflight/fix raporları; CLEAN_EXPERIMENT_REVALIDATION_PLAN; E3–E9 runner ve historical manifest/sonuçları; PAPER/QFL_IDS_SUBMISSION_FINAL.md; ilgili clean E2, federation ve data pipeline kaynakları.

**Yeni deney ve yeni maliyet ölçümü yoktur. E3–E9 clean sonuçları oluşturulmamıştır.**

