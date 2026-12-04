# E3 Clean Non-IID Pilot — Seed 42, α = 0.1

**Durum: COMPLETED.** Bu rapor tek bir temiz veri seed–alpha koşusunu kapsar. İki federatif toplulaştırma kolu çalıştırıldı. Sonuçlar çok-seed doğrulaması veya genel Non-IID etkisi kanıtı değildir.

## 1. Deney konfigürasyonu

E3 clean rare-class seed 42, Dirichlet α=0,1 koşulu; train-only 46→4 PCA dönüşümü, sabit dört kübitli quantum fidelity kernel ve synthetic landmark kaynaklı rank-16 Nyström özellikleriyle çalıştırıldı. Üç istemci beş turun tamamına katıldı. Yerel optimizasyon SGD, Crammer–Singer, 3 epoch, learning rate 0,20 ve regularization 0,20 kullandı. Kernel/gradient altörnekleme sınırı 64'tür. Quantum noise kapalı, privacy etiketi locality idi; bu etiket Differential Privacy veya secure aggregation anlamına gelmez.

İki yöntem fed_sample ve fed_class_noise olarak çalıştırıldı. Config SHA-256: fa220505034e86b8ddb160a13452672ddbc410814daad9c2de97acc304246aa5. E1 preprocessing SHA-256 her iki kolda eeb9e61955c470e70157e6cb5c5920f3bbefe00c56da22c2f344e2fc2f4d1644 olarak doğrulandı.

## 2. Veri, preprocessing ve partition doğrulaması

Temiz Rare-Class artifact'leri 600×46 train, 1.000×46 validation ve 5.000×46 test satırıdır. Artifact ve kaynak CSV fingerprint'leri çalışma manifestine kaydedildi. Split overlap: train–validation=0, train–test=0, validation–test=0. Seed-42 E1 preprocessing nesnesi train'den fit edilmiştir; üç splitte yalnızca transform uygulanmış ve E1 kodlanmış artifact'leriyle bit düzeyinde eşitlik doğrulanmıştır. Eski CSV örnekleme ve tarihî cache kullanılmadı.

Partition sınıf bazında Dirichlet çekilişi kullanan src.data_pipeline.dirichlet_partition ile oluşturuldu; IID fallback yoktur. 600 train satırının tamamı tam bir kez atanmış; yinelenen indeks, boş istemci veya forced rebalance görülmemiştir.

| İstemci | N | Benign | DDoS | DoS | Mirai | Recon | Spoofing | Web | BruteForce | Malware | Sınıf sayısı | Normalize entropi |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 318 | 9 | 241 | 0 | 0 | 0 | 19 | 49 | 0 | 0 | 4 | 0.349323 |
| 1 | 169 | 0 | 114 | 26 | 12 | 0 | 0 | 0 | 8 | 9 | 5 | 0.474203 |
| 2 | 113 | 1 | 1 | 38 | 18 | 50 | 1 | 1 | 2 | 1 | 9 | 0.591867 |
| Global | 600 | 10 | 356 | 64 | 30 | 50 | 20 | 50 | 10 | 10 | 9 | — |

Gerçekleşen weighted JSD-to-global 0,142556 nat, örnek sayısıyla ağırlıklı normalized entropy 0,430176, istemci boyut CV 0,432570 ve eksik istemci-sınıf çifti sayısı 9 oldu. Bu ölçümler yalnızca bu partition'ı tanımlar.

## 3. Model sonuçları

Birincil metrik sabit dokuz sınıf ve zero_division=0 ile hesaplanan test Macro-F1'dir. Test seti checkpoint seçimi için kullanılmadı. Her iki kol validation fixed-9 Macro-F1, ardından validation BA, ardından daha az tur kuralıyla 5. turu seçti.

| Yöntem | Seçilen round | Val Macro-F1 | Val BA | Test Accuracy | Test BA | Test fixed-9 Macro-F1 | Weighted-F1 | Toplam süre (s) | İletişim maliyeti |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fed_sample | 5 | 0.120098 | 0.177778 | 0.587600 | 0.198215 | 0.129630 | 0.486494 | 39.983 | 101,396 bytes |
| fed_class_noise | 5 | 0.122193 | 0.178889 | 0.588000 | 0.199326 | 0.130083 | 0.487664 | 46.011 | 101,396 bytes |

fed_class_noise − fed_sample farkı: Accuracy +0,0004; BA +0,001111; Macro-F1 +0,000454; Weighted-F1 +0,001170. Bu tek pilotta küçük, betimleyici bir farktır; tutarlı üstünlük veya istatistiksel anlamlılık göstermez. Toplam süre sütunu her kolun federatif eğitim ve test değerlendirmesini içeren sonuç kaydındaki run süresidir. Kernel zamanı ayrıca 30,548 s ve 35,403 s olarak ölçüldü; iki kolun run süresi toplamı yaklaşık 86,0 s, manifest başlangıç-bitiş aralığı yaklaşık 94 s'dir. Bu süreler tek makinedeki yazılım simülasyonuna aittir.

İletişim muhasebesi her iki kolda upload 39.581 byte, download 61.815 byte olarak kaydedildi. Bu serileştirilmiş payload hesabıdır; gerçek ağ aktarımı, gecikme veya edge maliyeti değildir.

### 3.1. Round bazında validation gelişimi

| Round | fed_sample Val Macro-F1 | fed_sample Val BA | fed_class_noise Val Macro-F1 | fed_class_noise Val BA |
|---:|---:|---:|---:|---:|
| 1 | 0.078482 | 0.111111 | 0.078482 | 0.111111 |
| 2 | 0.087335 | 0.116667 | 0.095875 | 0.127778 |
| 3 | 0.113094 | 0.155556 | 0.115987 | 0.163889 |
| 4 | 0.117408 | 0.169444 | 0.120271 | 0.177778 |
| 5 | 0.120098 | 0.177778 | 0.122193 | 0.178889 |

Her iki yöntemde validation Macro-F1 turlar boyunca yükseldi; en yüksek değer 5. turdaydı. Bu yalnızca seed 42 / α=0,1 koşusunun gözlemidir.

## 4. Aggregation ağırlıkları ve eşleşme

İki yöntem aynı partition fingerprint'ini 48312b81657f18dca8a7c741636bfdc0ff482b17c9944f9b3053c1be368b182a, aynı synthetic landmark SHA-256'sını 1d85d5f96f74829a187826efacf11e5d250c7cab3cee78b3ad70e4e2db1e017a, aynı Nyström dönüşüm SHA-256'sını 95224be3d07dff32a14fbee2286f08f976645112043bc01657b8c1f0ebcb9dd3 ve aynı başlangıç state özetini 3fdab9c0e489 kullandı. Her round'da etkin Nyström rank 16'ydı.

| Yöntem | İstemci 0 | İstemci 1 | İstemci 2 | Round'lar arası değişim | Toplam |
|---|---:|---:|---:|---|---:|
| fed_sample | 0.530000 | 0.281667 | 0.188333 | Sabit | 1.000000 |
| fed_class_noise | 0.554422 | 0.256158 | 0.189420 | Sabit | 1.000000 |

fed_sample istemci örnek sayısı oranlarını kullanır. fed_class_noise örnek sayısına ek olarak destek eşiğine göre sınıf kapsamı ve yapısal kernel kalite bileşenleriyle ağırlığı düzenler; kernel quality değerleri istemciler için 0,43 / 0,26 / 0,53'tür. İkinci yöntem istemci 0'ın payını yaklaşık 2,44 yüzde puan artırıp istemci 1'in payını yaklaşık 2,55 puan azalttı. Buradaki noise ifadesi fiziksel kuantum gürültüsü anlamına gelmez; quantum noise kapalıydı. Her round'da katsayılar 1'e normalize edildi.

## 5. Sınıf bazında test sonuçları

| Sınıf | Support | fed_sample P | R | F1 | fed_class_noise P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Benign | 100 | 0.071181 | 0.410000 | 0.121302 | 0.070690 | 0.410000 | 0.120588 |
| DDoS | 2,825 | 0.728258 | 0.998938 | 0.842388 | 0.731088 | 0.998938 | 0.844278 |
| DoS | 501 | 0 | 0 | 0 | 0 | 0 | 0 |
| Mirai | 300 | 0 | 0 | 0 | 0 | 0 | 0 |
| Recon | 453 | 0 | 0 | 0 | 0 | 0 | 0 |
| Spoofing | 200 | 0.139147 | 0.375000 | 0.202977 | 0.140511 | 0.385000 | 0.205882 |
| Web | 433 | 0 | 0 | 0 | 0 | 0 | 0 |
| BruteForce | 100 | 0 | 0 | 0 | 0 | 0 | 0 |
| Malware | 88 | 0 | 0 | 0 | 0 | 0 | 0 |

Her iki yöntemde DoS örneklerinin tamamı DDoS olarak sınıflandırıldı (501/501). Mirai'nin 298 örneği Benign, 2 örneği Spoofing tahmin edildi. fed_sample Malware örneklerini 45 Benign, 6 DDoS ve 37 Spoofing; fed_class_noise ise 45 Benign, 4 DDoS ve 39 Spoofing olarak sınıflandırdı. DDoS Recall neredeyse 1 olsa da DoS, Mirai, Recon, Web, BruteForce ve Malware Recall sıfır kaldı. Yüksek Accuracy, DDoS ağırlıklı test dağılımı ve sınıf çökmesini gizleyebilir. Tek test örneklemi nadir sınıflar için genelleme iddiasına yetmez.

Confusion matrix satırları gerçek, sütunları tahmin sınıfıdır; sınıf sırası Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware.

- fed_sample: [[41,34,0,0,0,22,3,0,0], [0,2822,0,0,0,2,1,0,0], [0,501,0,0,0,0,0,0,0], [0,298,0,0,0,2,0,0,0], [171,126,0,0,0,156,0,0,0], [73,46,0,0,0,75,6,0,0], [196,34,0,0,0,203,0,0,0], [50,8,0,0,0,42,0,0,0], [45,6,0,0,0,37,0,0,0]].
- fed_class_noise: [[41,33,0,0,0,23,3,0,0], [0,2822,0,0,0,2,1,0,0], [0,501,0,0,0,0,0,0,0], [0,298,0,0,0,2,0,0,0], [173,122,0,0,0,158,0,0,0], [74,41,0,0,0,77,8,0,0], [197,31,0,0,0,205,0,0,0], [50,8,0,0,0,42,0,0,0], [45,4,0,0,0,39,0,0,0]].

## 6. Checkpoint, model state ve provenance denetimi

Her iki kol validation ile 5. turu seçti ve seçilen checkpoint ayrı selected_validation_checkpoint.pkl dosyasına yazıldı. Dosya SHA-256'sı kaydedilen tam değerle eşleşti:

| Yöntem | Checkpoint dosya SHA-256 | Seçilen state özeti (12 hex) | Final test state özeti (12 hex) | Eşit |
|---|---|---|---|---|
| fed_sample | 8bdf2822f30a951e26c6791bd139c564c03fa8d509afc2fdeb10082d8f53b3a0 | 39920bda5d36 | 39920bda5d36 | Evet |
| fed_class_noise | 028268288bde5ed8c51bce28c23896fb6f37cb9a122eea041bffd39657de76a5 | 31d2d211bc04 | 31d2d211bc04 | Evet |

State değerleri tam state SHA-256 değil, 12 hexadecimal karakterlik öneklerdir; checkpoint dosya hash'leri tam SHA-256'dır. Manifest testin checkpoint seçiminde kullanılmadığını kaydeder. Her round için rank 16 ve aggregation katsayı toplamı 1 olarak doğrulandı. İki kolun dataset, partition, landmark, Nyström ve başlangıç state provenance değerleri eşleşti.

## 7. E2 IID seed-42 referansıyla betimleyici karşılaştırma

E2 Clean Rare-Class Seed 42'de fed_sample Macro-F1/BA 0.094912/0.230625; fed_class_noise 0.094484/0.230368 idi. E3 α=0,1'de değerler sırasıyla 0.129630/0.198215 ve 0.130083/0.199326 oldu. Bu iki tek-koşul farkı fed_sample için Macro-F1 +0.034718 ve BA −0.032410; fed_class_noise için Macro-F1 +0.035599 ve BA −0.031042'dir.

Bu kıyas yalnızca betimleyicidir: E2 IID, E3 Non-IID ve burada yalnızca tek seed-alpha koşulu vardır. Genel veya nedensel Non-IID etkisi çıkarılamaz. Sınıf karışıklığının yönü de farklıdır: E2 raporunda DDoS çoğunlukla DoS'a atanırken, bu E3 pilotunda tüm gerçek DoS örnekleri DDoS'a atandı. Kaynak: E2_CLEAN_RARE_SEED42_ATTEMPT02_RESULTS_REPORT.md; E2 ham sonuçları.

## 8. Teknik doğrulama ve bilimsel yorum

Teknik doğrulama başarılıdır: clean artifact ve preprocessing doğrulandı; partition eksiksiz ve benzersizdir; iki kol aynı partition/landmark/map/başlangıç durumunu kullanmıştır; 5 round'un tümünde etkin rank 16 ve normalize ağırlıklar görülmüştür; seçilmiş checkpoint SHA ve testte kullanılan state doğrulanmıştır. Model utility'si sınırlıdır: testte DDoS yakalanırken altı saldırı sınıfının Recall'ı sıfırdır. fed_class_noise'in bu koşudaki küçük skor artışı genel üstünlük kanıtı değildir. Çalışma tek süreçli yazılım simülasyonudur; gerçek süreç/cihaz izolasyonu, secure aggregation, DP veya fiziksel ağ ölçümü değildir.

## 9. Kalan E3 koşullarına readiness

Seed 42 / α=0,1 pilotu teknik olarak tamamlandı. Diğer 11 seed-alpha koşulu otomatik başlatılmadı. Readiness hazırlıkları bu koşullar için önkontrolleri desteklese de düşük nadir-sınıf Recall'ı utility açısından dikkat gerektirir. Sonraki E3 koşulları için yeni açık talimat gerekir. Bu tek pilot alpha eğilimini, Non-IID etkisinin genel yönünü veya aggregation üstünlüğünü doğrulamaz.

## 10. Kaynaklar ve üretilen artifact'ler

Birincil kaynaklar: results/clean_revalidation/e3_rare_seed42_alpha0.1/run_manifest.json; results.json; her iki yöntem klasöründeki experiment_manifest.json, round_metrics.csv, test_metrics.json, raw_results.csv, selected_validation_checkpoint.pkl ve checkpoint_round_01.pkl–checkpoint_round_05.pkl; clean E1 seed 42 manifest/artifact'leri; E2_CLEAN_RARE_SEED42_ATTEMPT02_RESULTS_REPORT.md.

Bu dosya pilotun ayrı sonuç raporudur. E1/E2, tarihî E3, diğer seed-alpha koşulları ve akademik makale değiştirilmedi.
