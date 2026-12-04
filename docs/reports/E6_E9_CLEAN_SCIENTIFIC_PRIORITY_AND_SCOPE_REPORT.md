# QFL_IDS — E6–E9 Clean Bilimsel Gereklilik, Öncelik ve Kapsam Raporu

Denetim türü: Salt okunur bilimsel kapsam incelemesi
Tarih: 2026-10-30
Durum: Eğitim, deney, dry-run, test, kod/config veya makale değişikliği yapılmadı. Yalnız bu rapor oluşturuldu.

## 1. Güncel QFL_IDS deney durumu

İncelenen kayıtlar: E1 Rare-Class Clean üç seed; E1 Natural Clean seed 42; E2 Rare-Class Clean üç seed; E3 Non-IID Clean 12/12 seed-alpha koşulu; E5 Clean 18/18 seed-condition koşulu tamamlandı. E4_CLEAN_AGGREGATION_READINESS_REPORT minimum clean kapsam için NOT REQUIRED / DEFER kararı verir. E6–E9 clean validation başlamadı. Bu, mevcut manifest ve raporların durum özetidir; deneyler yeniden üretilmedi.

## 2. E1–E5 Clean bilimsel bulguları

- E1 Natural seed 42: sabit quantum-kernel Macro-F1 0.1541; aynı PCA4 gösterimindeki RBF-SVM 0.1673. Rare-Class üç seed raporu klasik ağaç ansambllarının güçlü, QKSVM’nin ise RBF’ye karşı tutarsız olduğunu bildirir. Quantum advantage gösterilmemiştir.
- E2 üç seed ortalaması Macro-F1: fed_sample 0.132639, fed_class_noise 0.132707, merkezi rank-16 Nyström SVC 0.180548. Federatif iki kol neredeyse eşittir. Merkezi SVC ve federatif SGD farklı solver/objective kullandığından fark yalnız federasyona bağlanamaz.
- E3 üç seed × alpha={0.1,0.5,1,10}: gerçekleşen client dağılımları/JSD ve fed_sample ile birleşik fed_class_noise ölçüldü. Macro-F1 alpha ile monoton değişmedi; aggregation farkı seed ve koşula göre işaret değiştirdi. E3 yerel epoch, katılım, client sayısı veya E9 quality-only intervention değildir.
- E4: E3 clean, sample-weighted ve birleşik class-coverage/kernel-quality kollarını karşılar. Tarihî Uniform, FedProx ve coordinate median kolları clean doğrulanmamıştır.
- E5: raw_off ve clip_only sonuçları raporlanan Macro-F1/BA bakımından eşit; clipping’in update’i gerçekten küçültmesi NOT MEASURED. Dört Gaussian condition’da üç seed’in her birinde Macro-F1 ve BA clip_only’ye göre düştü. Macro-F1 ortalamaları epsilon 0.5/1/2/5 için 0.065236/0.056951/0.048308/0.038977; BA 0.136389/0.132297/0.153045/0.120849. Sınıf tahmin çökmesi görüldü. Tek secure RNG draw/seed-condition vardır; formal end-to-end DP veya noise-draw varyansı kanıtlanmadı.

Rare-Class quota doğal saldırı prevalansı değildir. Üç seed aynı CICIoT2023 kaynağından örneklenmiştir, bağımsız veri kümeleri değildir.

## 3. Makale araştırma soruları ve kanıt haritası

Makalenin §1.6’sındaki RQ’lar ve clean kanıt:

| Research Question | Makale iddiası | Gerekli kanıt | Mevcut clean kanıt | Eksik kanıt | İlgili deney |
|---|---|---|---|---|---|
| RQ1 | Sabit quantum kernel ve Nyström IDS’de nasıl davranır? | Eşleşmiş baselines, kernel/Nyström tanıları, seed ve sınıf sonuçları | E1 rare 3 seed/Natural 42; E2 merkezi Nyström | Exact-kernel vs Nyström/rank etkisi clean tek-faktör ayrıştırılmadı | E1/E2; diagnostic |
| RQ2 | Client label heterogeneity ve aggregation etkisi | Gerçekleşen dağılımlar/JSD ve matched kollar | E3 clean alpha/JSD, fed_sample vs combined fed_class_noise; tutarlı üstünlük yok | Compute/participation ve quality-only faktörü | E3; E7/E9 koşullu |
| RQ3 | Update clipping/Gaussian utility ve privacy sınırı | Eşleşmiş conditions, mechanism/accounting ve claim boundary | E5 clean 18/18; narrow client-update result | RNG draw varyansı, end-to-end privacy | E5 |
| RQ4 | Measurement readout bit flips kernel/classification’i nasıl etkiler? | Aynı data/map içinde p seviyeleri, kernel PSD/error ve utility | Yalnız historical E6; clean E6 yok. Ayrı extended depolarizing validation başka kanaldır | Clean readout validation; donanım kanıtı bu simülasyonla sağlanamaz | E6 |
| RQ5 | Compute/participation heterogeneity, client count ve train scale utility/cost’u nasıl etkiler? | Müdahaleleri ayıran budget-matched koşullar ve maliyetler | Tarihî E7/E8; E3 yalnız client label heterogeneity | Clean E7/E8; gerçek ağ, enerji, edge ölçümü yok | E7/E8 koşullu |
| RQ2 katkısı | Class coverage sabitken kernel-quality factor etkisi | Yalnız quality factor değişen matched ablation | E3 combined class×quality | E9 quality-only clean değil | E9 koşullu |

## 4. E6 tarihî uygulama denetimi

E6 runner’ı p={0, 0.001, 0.01, 0.05, 0.1} seviyelerinde ölçüm-readout bit flip’lerini analitik olarak hesaplar. Dört ölçüm bitinde bağımsız simetrik bit flip varsayılır. İdeal 16 outcome dağılımından noisy all-zero olasılığı kernel değeri olarak alınır:
K_p(x,y) = Σ_z P(z|x,y) p^|z| (1-p)^(4-|z|).
Bu, kernel matrisine sonradan rastgele bozulma eklemek değildir; analitik ölçüm readout confusion channel’dır. Kapı depolarizing kanalı, finite-shot noise veya donanım kalibrasyonu değildir; n_shots=0’dır.

Seed başına aynı historical 600/1000/5000 split ve 16 landmark p seviyelerinde sabittir. SVC C validation Macro-F1 ile {0.1,1,5,10} içinden seçilir; test seçime girmez. İki yönlü noisy kernels ortalanır, Kmm simetrikleştirilir, eşik altı eigenvalues atılır. Historical E6 raporu negatif Kmm eigenvalue bulmadığını ve Nyström feature Gram’ının sayısal olarak PSD olduğunu söyler. Üç seed Macro-F1 ortalaması p=0’da 0.2254±0.0331, p=0.1’de 0.2138±0.0187; effective rank 1.6708’den 1.5983’e, 64-row train-only approximation error 0.6036’dan 0.5587’ye değişir. p=.1 paired Macro-F1 farkı −0.0116±0.0298; seed yönleri karışık. Mirai recall p=0’da da düşüktür.

## 5. E6 bilimsel gereklilik kararı

E6 manifesti eski E4 split/map arşivini ve academic_rare_class config’i kullanır; kaynak E2 historical sampled split’leridir. Split/array/landmark hash’leri koşu içi provenance’dır, clean NPZ fingerprint değildir. E6 clean split-overlap audit’i raporlanmamıştır. E6 historical code kontrollü olmakla birlikte E1–E5 clean artifact’leriyle aynı veri kanıtı değildir.

Karar: REQUIRED WITH NARROWED CLAIMS, yalnız RQ4/readout sonucu clean-validated korunacaksa. Temiz tekrar yalnız analitik readout channel simülasyonunu destekler; real NISQ, gate robustness, hardware deployment iddiasını desteklemez. Sonuç historical/exploratory bırakılır veya RQ4 kapsamdan çıkarılırsa clean E6 ertelenebilir.

## 6. E7 tarihî uygulama denetimi

E7 üç seed’de 600/1000/5000, 3 client, alpha=1, rank16, subsample64, SGD/Crammer–Singer, LR .20, 5 round ve fed_sample kullanır; DP/readout noise kapalıdır. H0 epoch=[3,3,3]; H1=[1,2,3] full participation; H2=[3,3,3] partial participation; H3 heterojen epochs + aynı partial schedule; budget-matched H0=[2,2,2]. Partial schedule rounds 1/2/4’te tüm istemciler, 3/5’te client 0 ve 1; active weights normalize edilir. Gerçek optimizer step sayacı kullanılmıştır. H1−budget-matched H0 Macro-F1 −0.0058±0.0161, işaretler karışık. Partial participation recorded serialized bytes’ı azaltmıştır; gerçek ağ ölçümü değildir.

## 7. E7/E3 örtüşme analizi

| Soru | E3 Clean kapsamı | E7 ek müdahalesi | Örtüşme |
|---|---|---|---|
| Client class support/size, entropy/JSD | Evet, alpha ve gerçekleşen dağılımlar | Alpha=1 historical partition sabit | Bu alt soruda clean E3 yeterli |
| Local epoch/compute heterogeneity | Hayır | [1,2,3] vs [2,2,2] / [3,3,3] | E3 yerine geçmez |
| Partial participation | Hayır, E3 3/3 | Round schedule | E3 yerine geçmez |
| Compute × participation | Hayır | H3 birleşik kol | E3 yerine geçmez |
| Quantum noise heterogeneity | Hayır | E7 v2 noise kapalı; ayrı extension | Ayrı soru |

E7 historical E4 sampled data/map kaynaklıdır; clean NPZ provenance değildir. Gerçek client process, device, compute capacity ölçülmemiştir.

## 8. E7 gereklilik kararı

Karar: NOT REQUIRED / DEFER minimum clean kapsam için; makale RQ5’te local compute/partial participation etkilerini clean evidence olarak koruyacaksa koşullu gereklidir. E3 yalnız label-distribution heterogeneity kanıtıdır. Tam historical E7’yi yeniden çalıştırmak otomatik zorunlu değildir; hangi RQ5 iddiasının tutulacağına göre minimum matched kollara indirilebilir.

## 9. E8 tarihî ölçeklenebilirlik denetimi

E8 v2, alpha=1, rank16, subsample64, 3 local epoch, 5 round, FedAvg, üç seed kullanır. E8-A: aynı 600 global train üzerinde 3/5/8 client; full budget 45/75/120 steps ve 5/8 client için 45-step matched arms. E8-B: 3 client sabit, nested train size 600/1200/2400, validation/test 1000/5000; train büyüyünce preprocessing o train üzerinde yeniden fit edilir.

E8-A ortalama serialized payload 3/5/8 client için yaklaşık 101.6/169.0/269.7 kB; full-budget Macro-F1 0.1669/0.1999/0.1803; step-matched 5/8 client Macro-F1 0.1933/0.1539. E8-B Macro-F1 600/1200/2400 için 0.1669/0.1531/0.1178; BA 0.2270/0.1920/0.2133. Monoton utility kazanımı yoktur. Runtime yaklaşık 32.65–38.59 s; peak RSS yaklaşık 236–242 MiB. RSS tüm Python sürecinin aralıklı ölçümüdür; payload serialized in-process accounting’dir, gerçek latency/bandwidth/network değil.

İlk E8 sürümünde E7 ile train sampling/preprocessing/partition eşleşmiyordu. V2, E7 H0 referansını sabitledi. Integrity audit historical E8 seed42’de train-val/train-test overlap bulmadı; validation-test’te bir BruteForce satırı, test içinde üç duplicate buldu. Permanent event ID olmadığından fiziksel event duplicate kesinleşmez. Clean E1/E2 split eşleşmesi yoktur.

## 10. E8 gereklilik kararı

Karar: NOT REQUIRED / DEFER. Clean revalidation’da 3–8 client veya 600–2400 train scale tabloları clean evidence olarak korunacaksa koşullu tekrar gerekir. E8, sınırlı software proxy’leri verir; fiziksel edge/network/deployment scalability iddiası için uygun kanıt türü değildir.

## 11. E9 gerçek ablation formülleri

src/federation.py gerçek weight formulas:
- fed_sample: raw weight r_k=n_k.
- fed_class_noise: r_k=n_k × coverage_k^α × kernel_quality_k^β.
- E9’da class_weight_exp=0, quality/noise_weight_exp=0.5: r_k=n_k×q_k^0.5, ardından omega_k=r_k/Σr normalize edilir.
- q_k, local kernel diagonal–off-diagonal spread ve PSD eigenvalue ratio heuristiğinden hesaplanır ve numerical range içinde clip edilir; calibrated device reliability/noise measurement değildir.
- E3 Clean fed_class_noise exponentleri .5/.5’tir: n_k×coverage_k^.5×q_k^.5; coverage n_classes/total_classes.

Dolayısıyla E3 combined rule, E9 quality-only değildir. E3’ün iki kolu sample-vs-combined karşılaştırması yapar; class ve quality faktörlerinin ayrı etkisi tanımlanamaz. E3 fed_sample yalnız kavramsal referansla eşleşir; E9 historical data/preprocessing/map/partition clean E3 ile birebir eşleşmediği için E3 rakamı E9 clean arm’ı yerine geçmez.

Historical E9: 3 seeds, alpha1, 3 clients, 600/1000/5000, rank16, subsample64, LR .20, 3 epochs, 5 rounds; her seed içinde kollar split/partition/landmark/map/init eşleşmiş, yalnız quality factor açılmıştır. Historical quality arm Macro-F1 0.1709±0.0473; paired Δ +0.00405±0.00948; seed deltas −.0010,+.0150,−.0019. Tutarlı üstünlük yoktur.

## 12. E9/E3 örtüşme ve gereklilik kararı

Karar: NOT REQUIRED / DEFER minimum kapsam için. Makalede izole quality-only contribution clean olarak korunacaksa 3 seed × 2 kol = 6 koşullu clean ablation gerekir. E3 combined class+quality sonucu E9 sayılmamalı. E9 bir quantum-vs-classical, Nyström removal veya agent ablation değildir; historical report aktif agent call-site olmadığını belirtir.

## 13. Dört deneyin kararı

| Deney | RQ | E1–E5 örtüşmesi | Yeni kanıt | Teknik risk | Tahmini koşu | Karar |
|---|---|---|---|---|---:|---|
| E6 readout | RQ4 | E5 farklı update noise; E3 ideal kernel; depolarizing study farklıdır | Clean readout utility/kernel response | Kernel/map/cache PSD ve class collapse | 3×5=15 | REQUIRED WITH NARROWED CLAIMS, RQ4 clean korunursa |
| E7 compute/participation | RQ5 | E3 yalnız label non-IID | Epoch, active participation, interaction | Schedule/step weights eşlemesi | full grid 15; compute-only matched minimum 6 | NOT REQUIRED / DEFER; claim’e koşullu |
| E8 software scale | RQ5 | E1–E5 trend oluşturacak scale yok | client/train-size proxy | Historical event identity, preprocessing, budget confounds | 7 unique cells×3=21; full-budget extras +6 | NOT REQUIRED / DEFER |
| E9 quality-only | RQ2/ablation | E3 combined | Quality multiplier isolated | heuristic validity and provenance | 2×3=6 | NOT REQUIRED / DEFER |

Run count fit/condition sayısıdır, kernel setup/C selection overhead dahil değildir.

## 14. E5 repeated-noise option

Her noisy epsilon×seed için toplam üç bağımsız secure RNG draw ve seed başına birer raw_off/clip_only kontrolü: 3×(2 controls + 4 epsilon×3 draws)=42 total fits. Mevcut 18 koşuya göre 24 ilave noisy fit. Bu, RNG draw variability sorusuna E6–E9’dan daha doğrudan yanıt verir; ancak üç draw/kol küçük kalır, data seeds bağımsız dataset değildir ve secure draw’lar deterministic replay olamaz. E5’de kaydedilen ~26–43 s/run kullanılarak 24 ek koşu için kaba 15–30 dakika bütçe düşünülebilir; bu ölçülmüş süre değil. Optional follow-up, current E5 claim için blocker değil. Noise-draw variance current design’dan NOT IDENTIFIABLE FROM CURRENT DESIGN.

## 15. Düşük performans mekanizma analizi

| Olası etken | Mevcut kanıt | Henüz ayrıştırılmayan |
|---|---|---|
| Kernel discriminability | E1 spektrumu yoğun; historical E6 effective rank ~1.6–1.7 | Nedensel performans etkisi clean controlled test değil |
| PCA4 | E1–E5 46→4 train-only PCA; E1 QKSVM RBF’yi geçmedi | PCA bileşen sayısı/ham features ablation yok |
| Nyström | Historical E6 rank16 relative error ~0.60 | Error doğrudan classifier loss değildir; rank sweep yok |
| Aggregation | E2/E3 tutarlı method üstünlüğü yok | Diğer aggregation/optimizer etkileri |
| Local optimizer | Merkezi SVC ile federated SGD farklı; 5 round | E2 performans farkını solver/federation ayırmıyor |
| Class imbalance | Düşük rare-class support, class collapse | Rare quota doğal prevalence değil; class weight cause isolated değil |
| Non-IID | E3 JSD ölçümü; alpha-score monoton değil | Partition size/support/local sample etkileri birlikte değişir |
| Gaussian update noise | E5 clean tüm eps kollarında utility düşüşü | RNG draw vs sample variation ayrılamaz; formal DP değil |
| Circuit/readout noise | Historical E6 p=.1’de düşüş; ayrı depolarizing validation | Clean split/hardware yok; farklı noise channels |

Daha fazla düşük Macro-F1 toplamaktan daha açıklayıcı olabilecek sonraki diagnostic sınıfı: aynı clean encoded split ve aynı classifier/optimizer altında exact kernel vs rank-16 Nyström approximation/conditioning ve eşleşmiş klasik-kernel kontrolünü ölçmek; kernel discriminability, rank ve optimizer/federation etkilerini ayrı tutmak. Bu burada tasarlanmamış veya çalıştırılmamıştır; bir çalışma kapsam önerisidir.

## 16. Öncelik sıralaması

1. E6 clean readout, yalnız RQ4 empirical result clean kalacaksa: doğrudan ve E5’ten ayrı mekanizma.
2. E7 compute/participation, yalnız RQ5 bu alt iddialarla korunacaksa.
3. E9 quality-only ablation, özgül quality-only iddiası tutulacaksa.
4. E8 clean software scale, en yüksek provenance/bütçe yükü; tarihî sınırlar makale amacı için yeterli ise defer. Fiziksel scalability iddiasını hiçbir clean software E8 yükseltemez.

## 17. Minimum clean plan

- E6: Rare-Class clean seeds 42/123/2026 × p={0,.001,.01,.05,.1}; 15 model-condition, validation-only C selection, per-seed p0 shared reference, train-only map, metrics + symmetry/PSD/effective rank/approximation error. Bu readout doğrular, depolarizing heterogeneity değil.
- E7: Only if selected RQ5 claim retained. Compute-only narrow matched design [2,2,2] vs [1,2,3] × 3 seeds = 6 fits. Participation claim retained: pre-specified matched H0/H2 and if interaction desired H1/H3; full 5-condition grid is 15 fits, not automatically required.
- E8: Only if clean scale table retained: 3 seeds × 7 unique conditions (3/5/8 clients with 45-step controls plus train 600/1200/2400 nested) =21. Full budget client-count question adds 6.
- E9: Only if isolated quality claim retained: fed_sample vs n_k q_k^.5, 3 seeds =6; same clean data, partition, landmarks, map, init, optimizer; only aggregation quality factor changes.
- E5 repeats: optional 42 total fits, 24 more than current matrix.

## 18. Yeniden kullanılabilir clean sonuçlar

E1 clean rare seeds are baseline/preprocessor references; E2 clean three seed offers IID fed_sample/fed_class_noise/central Nyström arms; E3 clean 12 conditions directly answers the tested alpha and combined aggregation question; E5 clean 18 conditions supports its narrow update utility question. E3 can replace only E4’s matched common two arms. E1–E5 values are not E6 readout, E7 compute/participation, E8 scale, or E9 quality-only outcomes. Historical E6–E9 and homogeneous/heterogeneous depolarizing extension remain historical/exploratory, never relabel as clean.

Any cross-run reuse requires matching hashes for split, preprocessing, partition, kernel/landmark/map, initialization, optimizer, selection rule. Same row counts/seed label is insufficient.

## 19. Tahmini maliyet ve risk

Estimates below derive from local reports, are not new timings and are not guarantees. CPU details are absent; disk totals are not recorded.

| Work | Conditions | Historical reference | Planning estimate | Resource limits |
|---|---:|---|---|---|
| E6 clean | 15 + per-seed kernel precompute | historical multi-seed E6 ~27.5s; seed42 setup ~48.9s | reserve ~0.5–2h for clean build/validation/verification | old sampled RSS ~320.8 MiB; clean differs |
| E7 clean full | 15 (narrow compute-only 6) | runs in tens of seconds/condition; E3 near 30s band | ~10–30 min full execution | isolated client memory/disk unavailable |
| E8 clean | 21 (+6 full-budget extras) | ~32–39s/condition, ~236–242 MiB RSS | ~20–60 min | nested-data/kernel cost and output disk uncertain |
| E9 clean | 6 | historical ~34.8–39.1s/condition | ~5–15 min incl. setup | memory not isolated |
| E5 repeated | 24 extra / 42 total design | E5 clean ~26–43s/run | ~15–30 min for extra runs | checkpoint storage not measured |

Historical times may include cache hits and are not directly transferable. E6 reuse of any kernel cache needs clean data/feature-map hash linkage; historical cache must not be promoted to clean output.

## 20. Makalede korunabilecek iddialar

Clean-scope sınırlarıyla: E1 benchmark results (Natural seed42 ayrı ve tek seed; Rare three seeds ayrı); E2 central Nyström vs federated observation with optimization caveat; E3 tested alpha/JSD/combined aggregation outcomes; E5 specified update clipping/noise utility and explicit DP boundary; E3’s clean common FedAvg/combined-weight evidence as the narrow E4 overlap.

## 21. Daraltılmalı veya historical etiketlenmeli

- E6 table/readout: historical/exploratory until clean; remove hardware, real NISQ, gate robustness wording.
- Depolarizing homogeneous/heterogeneous extension: separate channel and preprocessing/data scope.
- E7 epochs/participation: historical software simulation; E3 only supports label-distribution heterogeneity.
- E8: historical 3–8 clients / 600–2400 rows proxy; no latency, bandwidth, energy, edge or deployment scaling claim.
- E9: historical quality-only, not E3 combined class-quality.
- E5: no end-to-end DP, record-level DP, DP-SGD, secure aggregation, privacy-leakage absence, or formal deployment guarantee.
- Any E6–E9 historical table in clean-validation narrative must be marked historical or omitted/narrowed.

## 22. Bilimsel sınırlamalar

1. Historical E6–E9 use old data/artifacts; clean NPZ equivalence not shown.
2. Persistent CICIoT event IDs are unavailable; duplicate rows cannot prove same physical event.
3. Rare-class support limits class-level generalization; quotas differ from natural prevalence.
4. Seeds are same source pool, not independent datasets.
5. Sequential single-process simulations do not measure real isolation or device heterogeneity.
6. Serialized bytes are not network traffic; RSS is process-level.
7. E5 Gaussian update, E6 readout bit flip, and depolarizing circuit channel are distinct.
8. E9 kernel-quality heuristic is not calibrated hardware/device quality.
9. Rank-16 approximation error bounds interpretation; lower error does not prove higher utility.
10. One secure noise draw/seed-epsilon prevents isolating noise-draw variance.
11. No result demonstrates QPU, edge network, secure aggregation or end-to-end DP.

## 23. PASS / PARTIAL / FAIL

| Alan | Karar | Dayanak |
|---|---|---|
| E1–E3 clean baseline/non-IID | PASS | Completed reports/manifests, read-only summary |
| E4 scope decision | PASS | E3 common clean arms cover bounded comparison |
| E5 clean narrow utility | PASS | 18/18 report, no end-to-end DP |
| E6 historical semantics | PASS | Readout runner and separate depolarizing implementation/report distinguished |
| E6 clean validation | PARTIAL / NOT DONE | RQ4 clean evidence absent |
| E7 historical scope | PASS (historical only) | Epoch/participation schedules recorded |
| E7 clean validation | PARTIAL / NOT DONE | E3 only overlaps label partition |
| E8 historical scope | PASS (bounded historical) | V2 metrics/proxy boundary documented |
| E8 clean validation | PARTIAL / NOT DONE | No clean provenance |
| E9 historical formula | PASS (historical only) | Formula and matched historical arms documented |
| E9 clean quality-only | PARTIAL / NOT DONE | E3 combined arm not isolated quality |
| Strong quantum/federation/privacy/deployment superiority | FAIL / UNSUPPORTED | Not supported by evidence boundary |
| Task constraints | PASS | No experiment, training, dry-run, code/config/test/paper/prior-artifact mutation |

## 24. REQUIRED / DEFER / NOT READY decisions

- E6: REQUIRED WITH NARROWED CLAIMS if RQ4/readout remains clean-validated; otherwise historical label and defer.
- E7: NOT REQUIRED / DEFER; conditional if clean compute/participation claims retained.
- E8: NOT REQUIRED / DEFER; conditional if clean software scale table retained. Physical scalability is NOT READY / SCIENTIFIC ISSUE with this design.
- E9: NOT REQUIRED / DEFER; conditional if isolated quality-only claim retained.
- E5 repeated noise: optional, not a blocker to narrow current E5 result; 42-fit design addresses draw variability descriptively only.

## 25. Sonraki tek önerilen deney ve teknik readiness

If RQ4 is retained as an empirical clean result, the highest-priority next experiment is E6 rare-class clean readout validation: 3 seeds × 5 p values (15 model conditions). Freeze the E1 Clean NPZ/preprocessor, analytic readout formula, per-seed landmarks/map shared across p, validation-only C selection, post-selection test, and kernel symmetry/PSD/rank/approximation diagnostics. Report per-class metrics and seed variation. This only supports the analytic software readout channel, never hardware. No execution is authorized by this scope review.

If the target paper retains only the clean-supported core (RQ1–RQ3 and E3 non-IID/aggregation), no E6–E9 retraining is a blocker; label those sections historical/exploratory or narrow/remove their claims.

Before any E6 execute, a separate read-only readiness stage should verify exact E1 clean file hashes, preprocessing identity, p-level cache policy, output/cache isolation, C selection, checkpoint/provenance, and test isolation. E6’s centralized SVC/noisy-kernel path is not automatically compatible with E3/E5 runners. E7–E9 preparation should wait for explicit claim scope.

## Kaynaklar ve izlenebilirlik

Read-only materials: PAPER/QFL_IDS_SUBMISSION_FINAL.md (§1.6, §3.5–3.8, §5.6–5.9, §6, §7.5, §8); E1 rare/natural reports; E2_CLEAN_RARE_THREE_SEED_COMPARISON.md; E3_CLEAN_NONIID_THREE_SEED_FOUR_ALPHA_RESULTS_REPORT.md; E4_CLEAN_AGGREGATION_READINESS_REPORT.md; E5_CLEAN_PRIVACY_SCIENTIFIC_SCOPE_REPORT.md, E5_CLEAN_PRIVACY_PROTOCOL_FREEZE_REPORT.md, E5_CLEAN_PRIVACY_THREE_SEED_SIX_CONDITION_RESULTS_REPORT.md; QFL_IDS_E2_E9_SCIENTIFIC_VALIDATION_PLAN.md; scripts/run_e6_nystrom_noise_multiseed.py, run_e7_budget_matched_multiseed.py, run_e8_multiseed_reference_consistent.py, run_e9_component_ablation_multiseed.py; src/e6_nystrom.py, noise_study.py, scalability.py, federation.py; historical E6–E9 result folders and HOMOGENEOUS_HETEROGENEOUS_NOISE_VALIDATION.md. Numeric values are transcribed from local reports/manifests; no external source check, metric recomputation or experiment rerun occurred.

## Nihai karar

Minimum clean scope: E3 and E5 already provide clean evidence; E4 repetition is not required. E6 is the highest-priority conditional clean experiment for RQ4. E7–E9 can be deferred unless their specific claims remain clean-validated. Historical E6–E9 findings must not be relabeled clean. Physical NISQ, network/edge scalability, end-to-end DP and universal superiority are unsupported.

Scope audit complete. No model training, experiment, dry-run, runner/config/test was performed or created.
