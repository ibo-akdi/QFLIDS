# QFL_IDS — E6 Clean Readout Implementation Readiness

**Karar:** E6 Clean altyapısı ilk p=0 pilotu için READY.  
**Deney durumu:** Model eğitimi çalıştırılmadı; E6 clean kernel matrisi, Nyström landmark ve SVC fit’i oluşturulmadı.  
**Frozen protokol:** Değiştirilmedi.

## 1. Frozen protokol eşleşmesi

Uygulama `E6_CLEAN_READOUT_PROTOCOL_FREEZE_AND_TECHNICAL_AUDIT_REPORT.md` kararlarını izler: CICIoT2023 Rare-Class Clean; seed 42/123/2026; split boyutları 600/1.000/5.000; 46 ham özellik, E1 train-fitted PCA4 açı temsili ve sabit dokuz sınıf. Sabit dört kübitli fidelity circuit üzerinde analitik, bağımsız simetrik measurement-readout bit-flip kanalı kullanılır. Gate depolarizing, phase damping, amplitude damping, finite-shot, E5 Gaussian update noise veya kernel’e rastgele perturbation eklenmemiştir.

p grid’i {0, 0.001, 0.01, 0.05, 0.1}; sentetik landmark sayısı 16; merkezi SVC C adayları {0.1, 1, 5, 10}, class_weight=balanced, decision_function_shape=ovr ve seed-specific random_state’tir. Birincil metrik Fixed-9 Macro-F1, ikincil Balanced Accuracy’dir. C seçimi validation Fixed-9 Macro-F1, eşitlikte daha küçük C’dir. Validation BA raporlanır, tie-break değildir. Son seçilen model train üzerinde tekrar fit edilip test yalnız seçim kilitlendikten sonra değerlendirilir. Toplam 15 koşul; 60 validation-adayı fit’i ve seçilen modelin yeniden fit edilmesiyle 75 fit çağrısı planlanır. Bunların hiçbiri bu readiness görevinde çalıştırılmadı.

## 2. Oluşturulan dosyalar

| Dosya | Amaç |
|---|---|
| `src/clean_e6_runner.py` | Fail-closed clean data/provenance, preflight, kernel/Nyström/SVC execute akışı ve artifact kaydı |
| `scripts/run_clean_e6.py` | Tek seed-condition CLI; `--execute` yoksa varsayılan davranış dry-run |
| `configs/e6_clean_rare_readout_reference.yaml` | Frozen seed, p, landmark, metric ve diagnostik yapılandırması |
| `tests/test_clean_e6_runner.py` | Sentetik/mock readout, selection, cache, output ve persistence testleri |

Tarihî `src/e6_nystrom.py` algoritması, E1–E5 runner’ları ve `src/federation.py` değiştirilmedi. E6 frozen protokol raporu, E1–E5 sonuçları, clean NPZ’ler, tarihî E6 artifact’leri ve makale değiştirilmedi.

## 3. Orchestration ve readout mekanizması

Yeni runner mevcut `readout_likelihood` ve `overlap_outcome_distributions` fonksiyonlarını kullanır. 16 outcome olasılığı dört bitte Hamming ağırlığına göre p ile ağırlıklandırılır; p=0 all-zero outcome identity kontrolüne, her outcome dağılımı toplamı 1 olma kontrolüne tabidir. p=0.1 için testte bağımsız hesaplanan analitik beklenen likelihood kullanılır. Config’te n_shots=0 ve gate noise kanalları kapalı olmalıdır. Bu E6 modeli simüle measurement readout etkisini ölçer; fiziksel donanım veya genel gate robustness kanıtı üretmez.

CLI config, seed, condition ve output parametrelerini zorunlu tutar. Seed ve condition allowlist’i sabittir; condition adı ve p eşleşmesi doğrulanır. Sadece tam beklenen output path’i kabul edilir. Var olan output reddedilir. Dry-run yalnız clean split/provenance doğrular; kernel, landmark, Nyström, SVC ve output üretmeden readiness özeti verir.

## 4. Clean veri, E1 preprocessing ve landmark paylaşımı

15 dry-run gerçek E1 Rare-Class Clean manifest/NPZ ve E1 preprocessing artifact’lerini doğruladı. Her seed için kaynak fingerprint, sample ve NPZ hash’leri; sınıf sırası/destekleri; train/validation/test split overlap; E1 preprocessing SHA ve üç splitte transform-only bitwise kimlik kontrol edildi. Sonuçlar 15 koşulda da PASS oldu. Train=600, validation=1.000, test=5.000; özellik boyutu 46’dan 4’e dönüşür; test üzerinde fit yapılmaz.

Landmarklar seed-specific `default_rng(seed).uniform(0, π, size=(16,4))` politikasıyla yalnız execute aşamasında üretilir; dry-run koordinat üretmedi. Generator, seed, count, encoded domain ve aynı-seed p-kollarında paylaşım kuralı raporlanır. İlk p=0 koşusu koordinat hash’ini run manifest’e yazar. Diğer p koşullarının execute akışı p=0 tamamlanmış manifestini ve landmark/data/preprocessing hash eşleşmesini zorunlu tutar. Tarihî landmark cache yüklenmez.

p değiştikçe Kmm, Knm ve Nyström dönüşümü ayrı hesaplanır. Kmm, dönüşüm ve kernel kimliği ayrı hash’lenir; cache identity seed, clean artifact, preprocessing, landmark, p, kernel source ve eigenvalue politikasını içerir. Bu sürüm kernel matrix cache dosyası üretmez. Aynı seed’de landmark hash sabit; p’ye özgü map hash’lerinin değişmesi geçerli ve beklenen bir durumdur.

## 5. Kernel diagnostikleri ve approximation error

Execute akışında forward/reverse farkı, Kmm simetri hatası, diagonal aralığı, özdeğer min/max ve negatif sayısı, eşik, retained/discarded rank, retained koşul sayısı, train Gram simetrisi/özdeğerleri/effective rank, finite değerler, feature boyutu ve p’ye özgü transform provenance kaydedilir.

Tarihî eşik korunur: max(1e-10, 1e-8 × max(lambda_max, 0)). Pozitif retained eigenvalue kalmazsa fail-closed hata oluşur. Train-only approximation diagnostik altkümesi her seed için aynı RNG ile train’den 64 satır seçer; validation/test bu seçimde kullanılmaz. Göreli Frobenius hata her p için kaydedilir. Feature Gram F Fᵀ PSD olsa bile bu, ham noisy readout kernel’in PSD olduğunu kanıtlamaz; negatif özdeğerler gizlenmez ve eşik çıktı görüldükten sonra değiştirilmez.

## 6. Validation C seçimi, metrikler ve test izolasyonu

Her p’de C={0.1,1,5,10} adayları yalnız train matrisinde fit edilir. Validation’da sabit dokuz etiket ve zero_division=0 ile Macro-F1 hesaplanır; eşitlikte küçük C seçilir. BA seçimi değiştirmez. Seçilen C kilitlenir; son SVC train’de fit edilir; test prediction ancak sonrasında çağrılır. Confusion matrix sabit Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware sırasındadır.

Sonuçlar Accuracy, Balanced Accuracy, Fixed-9 Macro-F1, Weighted-F1, sınıf precision/recall/F1/support ve confusion matrix’i içerir. Test metrikleri confusion matrix’ten tekrar üretilebilir. Gerçek sınıf desteği olmayan sınıf için metric convention sıfır destek ve zero_division=0 olarak açıkça belirtilmelidir; yalnız prediction tarafında bulunan sınıfın precision’ı 0 olarak raporlanır. Test etiketleri C seçimine girmez.

## 7. Estimator ve artifact provenance

Her run config/clean manifest/E1 manifest/NPZ/source/preprocessor/landmark/kernel/Kmm/Nyström hash’lerini bağlar. Seçilmiş C ve validation metrikleri kaydedilir. Seçilen ve testte kullanılan fit edilmiş SVC state’inin hash’leri ayrıca hesaplanır. Estimator saklanırsa ayrı immutable pickle, file SHA-256, benzersiz geçici dosya, flush/fsync, kapalı file handle ve hedef yokken aynı dosya sisteminde rename kullanılır. PermissionError başarı olarak yutulmaz. RUNNING→COMPLETED/FAILED durum geçişi yalnız bu yeni output içindeki manifestte atomik güncellemedir; sonuç ve estimator dosyaları üzerine yazılmaz. Federatif E3/E5 checkpoint biçimi E6’ya taşınmamıştır.

## 8. Cache ve output izolasyonu

Tarihî E6 runner’ı clean koşu için kullanılmaz; yeni runner sabit historical SOURCE_ROOT ya da historical kernel/map cache okumaz. Config legacy sampling/cache’i false olarak pinler. Çıktılar yalnız şu allowlist şablonundadır: `results/clean_revalidation/e6_rare_seed{seed}_readout_{condition}/`. Dry-run output veya parent oluşturmaz. Var olan output üzerine yazma, resume ve tarihî cache fallback’i reddedilir. 15 dry-run boyunca output path’leri mevcut değildi ve oluşturulmadı.

## 9. Test ve regresyon sonuçları

Odaklı komut: `pytest tests/test_clean_e6_runner.py tests/test_e6_nystrom_protocol.py -q --basetemp=tests/.pytest-tmp-e6-focused-final`

Sonuç: **48 passed, 15 warnings**. Kapsam: p=0 ideal all-zero kimliği; p=0.1 bağımsız Hamming-weight beklentisi; dört bit/16 outcome/normalizasyon; invalid p; readout yön ortalaması; p dispatch; synthetic landmark deterministikliği; p-specific cache/map kimlikleri; eigen eşik/negatif özdeğer/no-positive fail-closed; train-only approximation; C grid ve tie-break; fixed-nine metrikler; atomic immutable persistence ve simüle PermissionError; dry-run output/execute güvenliği.

15 odaklı uyarı, mevcut E6 PennyLane referans testinin (bir ideal overlap tutarlılık kontrolü; veri seti kernel/Gram matrisi değildir) matplotlib/pyparsing deprecation uyarıları ile yeni sınıf-metrik testindeki sklearn “y_pred contains classes not in y_true” uyarısıdır. Gerçek clean E6 kernel matrisi veya model eğitimi yapılmadı.

Tam regresyon komutu: `pytest tests -q --basetemp=tests/.pytest-tmp-e6-readiness`

Sonuç: **358 passed, 2 warnings, 0 failures**. İki warning de sklearn’in prediction’da y_true’da bulunmayan sınıflar olduğuna dair bilgilendirici uyarısıdır; biri yeni E6 zero-support metric testi, diğeri mevcut federation calibration testidir. Testler skip/xfail ile gizlenmedi.

## 10. On beş seed-condition dry-run sonucu

Her satırda seed/condition allowlist, config hash, clean data/NPZ/source, E1 preprocessing, split ayrıklığı, landmark policy, p dispatch, C grid/selection, cache ve output yolu doğrulandı. Eğitim, kernel, landmark, Nyström, fit ve output oluşturma bayrakları false kaldı.

| Seed | p_0 | p_0.001 | p_0.01 | p_0.05 | p_0.1 |
|---:|---|---|---|---|---|
| 42 | PASS | PASS | PASS | PASS | PASS |
| 123 | PASS | PASS | PASS | PASS | PASS |
| 2026 | PASS | PASS | PASS | PASS | PASS |

Toplam: **15/15 PASS**. Readiness matrisi dry-run için tamamlandı; bu sonuçlar gerçek E6 kernel/SVC çalıştırması değildir.

## 11. Config ve çalıştırma komutu

Frozen config SHA-256: `1195cf015984cd6edf19b0695736d5da7da5b3aabbe00fdb662a0e57f0c2b488`.

İlk gerçek pilot seed 42, p=0’dır. Doğrulanmış komut (bu görevde çalıştırılmadı):

```powershell
.\.venv-py310\Scripts\python.exe scripts\run_clean_e6.py --config configs\e6_clean_rare_readout_reference.yaml --seed 42 --condition p_0 --output results\clean_revalidation\e6_rare_seed42_readout_p_0 --execute
```

p=0 pilotu yalnız ideal readout kolunun gerçek kernel, landmark, Nyström, C seçimi ve artifact akışını doğrular. p>0 noisy kernel execution’ı ayrıca henüz çalıştırılmamıştır.

## 12. READY kararı ve henüz doğrulanmamış noktalar

| Başlık | Durum | Not |
|---|---|---|
| Frozen protocol | PASS | Bilimsel ayarlar korunuyor. |
| Clean data/E1 preprocessing | PASS | Üç seed artifact ve preprocessor doğrulandı. |
| Analytic readout unit tests | PASS | Sentetik probability vector’ları; veri kernel’i hesaplanmadı. |
| Kernel diagnostics/C selection logic tests | PASS | Küçük sentetik matris ve mock SVC kullanıldı. |
| Full regression | PASS | 358 passed, 0 failed. |
| 15-condition dry-run | PASS | 15/15; output üretmedi. |
| Cache/output isolation | PASS | Historical fallback yok; mevcut output reddediliyor. |
| Real clean E6 execution | NOT RUN | Kernel değerleri, retained rank, approximation error, seçilen C, skor, runtime/RSS ve SVC persistence gerçek pilotta doğrulanmalıdır. |
| Noisy p>0 execution | NOT RUN | p=0 pilotu noisy execution kanıtı değildir. |

**Nihai karar: E6 CLEAN IMPLEMENTATION — READY FOR FIRST p=0 PILOT.** Bu yalnız yürütme hazırlığıdır. Gerçek deney sonucu, gürültülü E6 kanıtı, fiziksel donanım değerlendirmesi veya genel quantum advantage iddiası değildir.

## 13. Bilimsel sınırlamalar

Üç seed aynı CICIoT2023 kaynağından örneklenir; bağımsız veri kümeleri değildir. Rare-Class quota doğal saldırı prevalansı değildir ve düşük destekli sınıfların genellemesi sınırlıdır. p grid’i yalnız analitik measurement-readout bit flip’i inceler; gate noise, finite-shot variance, hardware calibration veya fiziksel QPU dayanıklılığı içermez. p’de validation ile yeniden C seçildiğinden p’ler arası utility farkı kernel etkisine ek olarak model-selection tepkisini de içerir. Approximation-error düşüşü daha iyi sınıflandırma anlamına gelmez. Historical E6 ve E1 p=0 clean sonuçları clean E6 p=0 koşusunun yerine geçmez.

E1 Natural referansına ilişkin önceki kapsam raporunda görülen 0.1541/0.1673 sayıları, clean sonuç raporundaki fixed-nine QKSVM 0.1550416 ve PCA4 RBF-SVM yaklaşık 0.1731 ile tutarsızdır; bu farklı sampling protokolleri karıştırılmamalıdır. Bu uygulama readiness raporu, önceki raporu veya makaleyi değiştirmez.
