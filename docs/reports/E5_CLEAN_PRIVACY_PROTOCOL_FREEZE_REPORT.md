# E5 Clean Privacy Protocol Freeze ve Implementation Planı

**Tarih:** 29 Ekim 2026  
**Bilimsel karar:** **B — REQUIRED WITH NARROWED CLAIMS**  
**Protokol:** **FROZEN**  
**Runner / execute readiness:** **NOT READY**  
**Bu görevde:** salt-okunur inceleme ve protokol planı; eğitim, dry-run, runner/config/test geliştirme veya kaynak kod değişikliği yapılmadı.

## 1. Bilimsel araştırma sorusu ve iddia sınırı

Clean E5'in dondurulan araştırma sorusu:

> **Belirli client model-update L2 clipping ve Gaussian perturbation koşullarında, hedef noise/privacy-accounting parametresi değiştiğinde federatif IDS performansı nasıl değişmektedir?**

Bu çalışma yalnızca uygulanan update clipping/noise mekanizmasının sınıflandırma utility'siyle ilişkisini inceler. Formal end-to-end DP ispatı, DP-SGD, secure aggregation, membership inference veya privacy-leakage saldırı testi değildir. Epsilon değerleri mekanizmanın hedef accounting girdileridir; gözlenen deneyden hesaplanmış veya uygulama düzeyinde doğrulanmış privacy guarantee olarak adlandırılmayacaktır.

Önerilen paper dili: “target client-update accounting under the stated replacement-adjacency and basic-composition assumptions.” E5 sonuçları clean koşular tamamlanana kadar tarihî bulgu olarak kalmalıdır. Mevcut makalenin E5 bölümünde kapsam zaten sınırlanmış; ancak “DP-SGD”, tam sistem “privacy-preserving”, leakage yokluğu veya end-to-end DP gibi anlaşılabilecek ifadeler varsa daraltılmalıdır. Bu görevde makale düzenlenmedi.

## 2. Kaynak incelemesi ve clipping-only uygulanabilirliği

Gerçek uygulama `src/federation.py` içindedir; ayrı `src/privacy.py` veya `src/security_agent.py` yoktur.

### Clipping-only sorusunun sonucu

- `FedQKSVMClient.local_round` içinde `privacy_mode == "clip"` dalı, yerel SGD'nin oluşturduğu birleşik katsayı/bias update'ini `clip_joint_client_model_delta` ile L2 normu C'ye kırpar.
- Bu dal `privatize_client_model_delta` çağırmaz; Gaussian sampler çalıştırmaz, epsilon/delta bölüştürmez ve DP accountant üretmez.
- Tarihî `scripts/run_e5_dp_pilot.py` clipping-only kolunda doğrudan `FedQKSVMClient` kurup `privacy_mode="clip"` seçmiştir. Dolayısıyla davranış gerçek kodla desteklenmektedir.
- Genel `run_federated_experiment` API'si privacy mode allowlist'inde yalnızca `none`, `locality`, `dp` kabul eder; `clip` kabul etmez. DP secure modda ayrıca checkpoint/resume kullanımını reddeder.

**Sonuç:** clipping-only, client sınıfında mevcuttur fakat genel federation runner'da uçtan uca bir koşul olarak desteklenmemektedir. Tarihî pilot bu nedenle özel doğrudan server/client orchestration kullanır. Sonraki clean E5 runner'ı ortak E1–E3 akışını değiştirmeden, doğrudan ve E5'e özel bir koşu yoluyla `raw_off`, `clip_only` ve `dp/secure` dispatch'i yapmalıdır. `clip_only` DP olarak adlandırılmamalı ve privacy budget tükettiği gibi kaydedilmemelidir.

### Tarihî uygulama farkları

| Uygulama | Gerçek ayar / fark | Clean protokole etkisi |
|---|---|---|
| `run_e5_dp_pilot.py` | Seed 42; alpha1; eski E4 split/map; altı kol (raw, clip-only, dört epsilon); DP gürültüsü `simulation`; noise seed ve hassas update normu tanıları kaydedilmiş; seçim Macro-F1, eşitlikte erken round | Clipping-only kanıtı sağlar, clean veri değildir. Noise realization gizliliği için uygun sonuç saklama örneği değildir. |
| `run_e5_dp_multiseed_utility.py` | Seed 42/123/2026; eski E4 alpha1 split/partition/map; beş kol (unclipped DP-off + dört clipped/noisy); `secure` OS RNG; uniform weights; Macro-F1, eşitlikte erken round; 206.414 saniye | Makale üç-seed E5 sayılarını üretmiştir; clean sonuç değildir ve clipping/noise'ı tüm seed'lerde birbirinden ayırmaz. |
| `run_e5_dp_security_audit.py` | Seed42, secure RNG; altı clipping/noise kolu; eski E4 artifacts; privacy scope ve sampler logging için ek audit | Mechanism audit; clean multi-seed verification değildir. |
| `configs/privacy_dp.yaml` | Binary, 200/60/80 örnek, alpha .5, üç round, `fed_class_noise`, ε=4, simulation RNG | Genel/erken config; yukarıdaki E5 makale koşularının source config'i değildir. |

## 3. Clean veri, preprocessing ve E3 partition referansları

### 3.1 Dondurulan clean data protocol

| Alan | Sabit değer |
|---|---|
| Dataset / sampling | CICIoT2023 Rare-Class Clean; quota örneklemi, doğal prevalans değil |
| Seed | 42, 123, 2026 |
| Train / validation / test | 600 / 1,000 / 5,000 |
| Ham özellik / model girdisi | 46 feature; train-only scaler/PCA ile 4 PCA bileşeni |
| Sınıf sırası | Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware |
| Primary metric | Fixed-9 Macro-F1; sıfır tahmin sınıfının F1 katkısı sıfır |
| Secondary metrics | Balanced Accuracy, Accuracy, Weighted-F1; per-class Precision/Recall/F1 ve confusion matrix |

Artifact doğrulama kaynakları:

1. `results/clean_data_validation/rare_class/seed_{42,123,2026}/manifest.json` — protokol, seed, sampling algorithm, source CSV SHA-256, feature schema/identity ve seçilmiş örnek fingerprint/support bilgileri.
2. Aynı dizindeki `train.npz`, `validation.npz`, `test.npz` — her dosyanın tam SHA-256'sı; satır/label/sample fingerprint'leri manifest ile karşılaştırılmalı.
3. `results/clean_revalidation/e1_rare_seed{42,123,2026}/run_manifest.json`, `data/clean_encoded_splits.npz`, `data/preprocessor.pkl` — E1'e birebir artifact, class order ve train-fitted preprocessing eşleşmesi.
4. E3 alpha=1 clean run manifestleri — aynı clean/E1 artifact referansları ve partition/kernel provenance; yalnızca read-only kaynak.

Bu rapor hazırlanırken dosya ve manifestler salt okunur olarak kontrol edildi. E3 alpha1 run kayıtlarından E5 preflight'ta beklenen preprocessing ve partition değerleri:

| Seed | E1 preprocessing SHA-256 | Clean manifest SHA-256 | E3 alpha1 partition fingerprint | Client size |
|---:|---|---|---|---:|
| 42 | `eeb9e61955c470e70157e6cb5c5920f3bbefe00c56da22c2f344e2fc2f4d1644` | `974ea39c0640e9700eb15677a4fee2625258ff5231ee4fb7e5b47ef5c129db0f` | `b397a5a0c2159a176cddcb326ba0f2d718702d4cdcc75087c905aa5cea2fc7e3` | 103 / 215 / 282 |
| 123 | `fe9b5ee655c075f4c60dc7c6e3bbceabee59f27de1d7364694483cbeaf14b6d6` | `ea163e7353ba13abc5d1ee486baa19b445c9ea580660474c9cc2013e954dc29d` | `870f115855f775945af8dc5d6667e40d6401523ae7b6e01b8518a4cf15dda53d` | 162 / 359 / 79 |
| 2026 | `db9ce7b6f2cb06526cd952855a75e8ef986788c800f5bdda4cab63d63bb7136d` | `ad842c3da5c30dff133cfca16321bae97227bf296c0ab43a22c723f3fd034778` | `7747bf960c23e410daa94179d3d22a2194b3b7aeec53752c2d9024b7b1130e88` | 292 / 162 / 146 |

Seed 123 clean-manifest SHA-256 değeri salt-okunur biçimde `results/clean_revalidation/e3_rare_seed123_alpha1/run_manifest.json` içindeki kayıttan tam 64 hex karakter olarak doğrulandı. E5 preflight yine manifesti ve dosya fingerprint'ini canlı yeniden doğrulamalıdır; burada verilen kayıtlı referans, canlı doğrulamanın yerine geçmez.

Özellikle NPZ hash'leri E5 çalıştırmasından hemen önce dosyalardan hesaplanmalı ve `results/clean_revalidation/e3_rare_seed*_alpha1/run_manifest.json` içindeki `data_artifact_sha256` ile eşleşmelidir. E3 root `run_manifest.json` içindeki `partition.clients[].partition_sha256` ve her iki aggregation arm'ın `method_provenance.*.partition_fingerprint` alanları doğrulanmalı. E3 model checkpoint'leri veya E3 sonuç metrikleri E5'e yüklenmeyecektir.

### 3.2 Aynı seed içi eşleştirme

Her seed'in altı koşulu aynı splitler, preprocessor, feature representation, class-wise Dirichlet alpha1 client index partition, class support, fixed quantum kernel, synthetic landmark, Nyström transform, initial classifier state, optimizer ve eğitim budget'ını kullanır. DP noise her noisy kolda ayrı OS RNG çekimi üretir; bu nedenle koşullar aynı başlangıç state'inden başlar ancak round 1 sonrasında model trajectory'si eşleşmek zorunda değildir. Koşulun tek müdahalesi clipping/noise dispatch'idir. Test, validation round seçimi dondurulmadan açılmaz.

## 4. Federatif protokol ve checkpoint seçim kuralı

| Parametre | Frozen değer |
|---|---|
| Clients / participation | 3 / her round 3-of-3 |
| Partition | Seed'e bağlı class-wise Dirichlet, α=1.0; E3 clean α1 fingerprint read-only referans |
| Aggregation | Uniform, her istemci ağırlığı 1/3 |
| Kernel | Sabit 4-qubit fidelity kernel |
| Nyström | Synthetic landmarks, rank 16; kernel subsample cap 64 |
| Optimizer/objective | SGD; Crammer–Singer multiclass; regularization 0.20 |
| Local budget | 3 local epoch; learning rate 0.20 |
| Rounds | En fazla 5 |
| Checkpoint choice | Validation fixed-9 Macro-F1; eşitse validation Balanced Accuracy; yine eşitse daha erken round |
| Test | Checkpoint seçimi kilitlendikten sonra yalnızca bir nihai değerlendirme |

Tie-break kuralı Clean E2/E3 ile hizalandı. Tarihî E5 scriptleri Macro-F1 sonrası yalnızca erken round kuralı kullanıyordu. Clean E5'te Balanced Accuracy ikinci anahtar olur; bu yalnızca validation Macro-F1'in tam eşit olduğu durumda seçimi değiştirebilir. Bu fark run manifestte kaydedilmeli ve tarihî E5'ten yöntem farkı olarak raporlanmalıdır. Test metrikleri hiçbir seçime veya epsilon ayarına girmez.

## 5. Altı koşul ve 18 fitlik frozen matrix

Her seed için aşağıdaki 6 koşu, toplam **3 × 6 = 18 eğitim fit'i**:

| Condition ID | Clipping | Gaussian | Target ε | Target δ | Privacy mode anlamı |
|---|---|---|---:|---:|---|
| `raw_off` | Off | Off | — | — | Raw/unclipped referans (`locality` veya E5 dispatch eşdeğeri; DP değil) |
| `clip_only` | On, C=1 | Off | — | — | Clipping-only; Gaussian çağrısı/accounting yok; DP değil |
| `eps_0.5` | On, C=1 | On | 0.5 | 1e-5 | `dp`, secure RNG |
| `eps_1` | On, C=1 | On | 1 | 1e-5 | `dp`, secure RNG |
| `eps_2` | On, C=1 | On | 2 | 1e-5 | `dp`, secure RNG |
| `eps_5` | On, C=1 | On | 5 | 1e-5 | `dp`, secure RNG |

Gürültü eklenen kollardaki hedef ve parametre tablosu (beş round, basic composition):

| ε target total | Per-round ε | Per-round δ | Sensitivity upper bound Δ₂ | σ, coordinate SD | σ/Δ₂ |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.1 | 2×10⁻⁶ | 2.0 | 69.3889211455 | 34.6944605727 |
| 1 | 0.2 | 2×10⁻⁶ | 2.0 | 36.4183752236 | 18.2091876118 |
| 2 | 0.4 | 2×10⁻⁶ | 2.0 | 19.0983909338 | 9.5491954669 |
| 5 | 1.0 | 2×10⁻⁶ | 2.0 | 8.1611864312 | 4.0805932156 |

σ ve `σ/Δ₂`, `src/federation.py` kalibratörü ve E5 `results.json` mekanizma kayıtlarıyla eşleşen mevcut değerlerdir. Clean runner'da değerler aynı fonksiyon çağrısından tekrar üretilip manifestte kaydedilmeli; elle yazılmış tablo runtime config yerine geçmemelidir. `epsilon` alanının adı her yerde `target_epsilon` olmalı. `raw_off`/`clip_only` için epsilon/delta uydurulmamalı; `null` olmalı.

## 6. Privacy accounting, secure RNG ve saklama

### 6.1 Frozen mekanizma varsayımları

- Privacy unit hedefi: bir sabit istemcinin **tüm yerel eğitim veri kümesi**; komşuluk replacement adjacency, diğer istemcilerin verisi sabit.
- Her client'ın birleşik katsayı+bias model-update deltası istemci tarafında L2 norm `C=1` ile kırpılır.
- İki clipped delta arasındaki L2 sensitivity üst sınırı `2C=2`.
- Analitik Gaussian kalibrasyonu; beş ardışık release için temel bileşim `ε/5`, `δ/5`.
- Her client tüm round'lara katılır; sampling amplification yok.
- Secure RNG: `secrets.SystemRandom` üzerinden OS-backed randomness. Aynı data seed ile aynı noise realization garanti edilmez. Simulation RNG bununla eşdeğer değildir.
- Bu parametreler ideal mekanizmanın hedef accounting'idir; örnekleyici sonlu hassasiyetinin bağımsız formal audit'i yok. E5 secure RNG'yi formal DP ispatı olarak sunmaz.

### 6.2 Public metric ve hassas audit ayrımı

Genel E5 sonuç dosyasında yalnızca koşul düzeyi accuracy, balanced accuracy, fixed-9 Macro-F1, weighted-F1, per-class aggregate precision/recall/F1/support, aggregate confusion matrix, validation seçilen round ve validation metrics, `target_epsilon`, target δ, per-round ε/δ, σ, C, runtime, serialized communication bytes, RNG mode adı ve provenance hashes saklanabilir. Bunlar da update transcript'in muhasebesi dışında kalan evaluation/metadata'dır; DP-protected diye yayımlanamaz.

Varsayılan olarak saklanmayacak: per-client raw update veya tensor, noise vector/sample, RNG seed/state, client update norm listeleri, clipping öncesi norm, clip scale, client-level support ve doğrudan/indirekt private metadata. E5 multi-seed eski `results.json` içinde `postmechanism_update_norms` dizileri bulunabildiğinden, clean runner bu örneği kopyalamamalı. Bu denetim için ayrı audit gerekli olursa ACL'i kısıtlı dosyada, veri minimizasyonuyla tutulmalı; yine DP scope dışında olduğu açıkça yazılmalı.

`secure aggregation` yoktur. Server simülasyonda client başına noised update'i görebilir. Aynı Python süreci ham arrays'e erişebilir; data locality veya process isolation fiilen sağlanmış sayılmaz. NTFS/OneDrive erişim kontrolü de DP veya secure aggregation değildir.

### 6.3 Windows checkpoint güvenliği

Clean E5 uygulaması her validation iyileşmesinde seçilmiş round'u immutable `selected_validation_checkpoint_round_{r:02d}.pkl` dosyasına kaydetmelidir. Unique `.tmp` dosyası, write→flush/fsync→handle kapat→same-filesystem rename akışı; hedefin var olmaması, hash doğrulaması ve fail-closed persistence zorunludur. Checkpoint seçim metrikleri validation verisidir ve accountant kapsamı dışında kalır; sonuç klasörü ACL'i buna göre kısıtlı tutulmalı.

Manifestte checkpoint file SHA-256, selected state hash, final test state hash, selected round, validation metrics, config/data/partition/preprocessing/kernel/landmark/Nyström hashes tutulmalı. `selected_state_hash == final_test_state_hash` zorunlu PASS'tır. `run_federated_experiment` secure DP'de checkpoint'i yasakladığı için genel API guard'ı sessizce kaldırılmamalı; E5-specific orchestration kendi validation selection ve immutable persistence yolunu kullanmalıdır. Bu raporda checkpoint kodu değiştirilmedi.

## 7. E2/E3 clean artifact tekrar kullanım sınırı

| Kaynak | E5'te yeniden kullanılabilir | E5 sonucu yerine kullanılabilir mi? |
|---|---|---|
| Clean rare-class NPZ + seed manifest | Hash doğrulamasıyla read-only data/preprocessing girdisi | Hayır, E5 koşuları yine eğitilmeli |
| E1 seed-specific preprocessor/encoded split | Exact E1 manifest, feature identity, output encoding hash doğrulanırsa | Hayır |
| E3 α=1 partition indices/fingerprint | Aynı seed ve clean artifacts için read-only; E5 koşulları boyunca sabit ortak partition | Hayır |
| E3 synthetic landmark/Nyström transform | Sadece exact data/preprocess/kernel/angle config/hash eşleşirse read-only map girdisi | Hayır; E3 classifier sonucu checkpoint olarak alınmaz |
| E3 `fed_sample`/`fed_class_noise` test sonuçları | Bilimsel bağlam için read-only | Hayır: E5 aggregation uniform; E3 output sıfır-gürültü E5 baseline'ı değildir |
| E2 IID sonuçları | Sınırlı kıyaslama/bağlam | Hayır: partition, aggregation ve E5 koşu yapısı farklı |
| Tarihî E5 DP-off | Tarihî sonuç olarak | Hayır: eski E4 split/map, temiz sample identity değil |

Üç E3 α1 manifestindeki expected client partition fingerprint'leri ve boyutları §3'te dondurulmuştur. E5 preflight'ta her run manifestin partition hash'ini bu referansla eşleştirmek gerekir. NPZ dosya SHA'ları preflight sırasında direkt yeniden hesaplanıp E3 run manifest `data_artifact_sha256` ile karşılaştırılmalı; örnek raporundan hash kopyalamak yeterli değildir.

## 8. İstatistik planı

- Birincil sonuç: fixed-9 Macro-F1. İkincil: Balanced Accuracy.
- Seed bazında eşleştirilmiş farklar: `clip_only − raw_off`; `eps_{0.5,1,2,5} − clip_only`.
- Her fark için üç seed'in seed-bazlı değerleri, ortalama ve örnek SD (`ddof=1`) raporlanır.
- `eps_* − raw_off` ek olarak betimleyici gösterilir; clipping ve noise beraber değiştiği için ana noise etkisi yorumu clip-only farkına dayanır.
- Accuracy, Weighted-F1 ve per-class Recall/F1/confusion matrix ikincil/descriptive sonuçlardır. DDoS, DoS, Mirai, Web, BruteForce ve Malware ayrıca incelenir.
- Üç seed aynı CICIoT2023 kaynağından türetilmiş örneklemeler; bağımsız dataset replication değildir. Secure RNG'nin koşudan koşuya değişmesiyle tek draw/seed, seed ve noise-realization varyansını ayıramaz. SD istatistiksel üstünlük, epsilon'ın doğruluğu veya DP garantisi kanıtı değildir.

## 9. Kaynak ve çıktı planı

### 9.1 Çalışma/disk tahmini

Mevcut E5 multiseed artefaktı 15 koşu için `results.json` 577,825 B, `REPORT.md` 9,361 B, `PRIVACY_POLICY.md` 1,909 B ve bildirilen toplam runtime 206.414 saniyedir. 18 koşuya yalnızca oransal ölçekleme yaklaşık 247.7 saniye (4.1 dakika) ve metric JSON için yaklaşık 693,390 B verir. Bunlar **ölçülmüş clean E5 maliyeti değildir**; yeni koşul başına immutable checkpoint, manifest, config snapshot, log, clean preflight/kernel map maliyetleri bu sayılara dahil değil. Çalışma hostu ve Windows/OneDrive IO etkisi değişebilir. Uygulama aşamasında önce seed42 pilot ölçülmeli ve kalan koşu tahmini o gözleme göre güncellenmelidir. Diskte bu alt sınırın üzerinde boş alan bırakılmalı; exact checkpoint/output boyutu ilk pilot olmadan VERIFIED sayılamaz.

### 9.2 Output izolasyonu ve fail-closed sıra

Her seed-condition ayrı, önceden var olmaması gereken klasöre yazılır:

`results/clean_revalidation/e5_rare_seed{seed}_alpha1/{condition_id}/`

Run başlatmadan önce condition ve seed allowlist'i, config-seed-output eşleşmesi, clean artifacts, E1 preprocessing, E3 partition, kernel/map identity, no-cache, boş output, checkpointer ve hesaplanan sigma doğrulanır. Fail/PARTIAL koşu resume edilmez; eski E1/E2/E3/E5, pilot ve FAILED klasörlerine yazma yasaktır.

| Sıra | Seed | Condition | Output sonu |
|---:|---:|---|---|
| 1 — ilk pilot | 42 | `raw_off` | `e5_rare_seed42_alpha1/raw_off` |
| 2 | 42 | `clip_only` | `e5_rare_seed42_alpha1/clip_only` |
| 3 | 42 | `eps_0.5` | `e5_rare_seed42_alpha1/eps_0.5` |
| 4 | 42 | `eps_1` | `e5_rare_seed42_alpha1/eps_1` |
| 5 | 42 | `eps_2` | `e5_rare_seed42_alpha1/eps_2` |
| 6 | 42 | `eps_5` | `e5_rare_seed42_alpha1/eps_5` |
| 7–12 | 123 | Aynı sıra | `e5_rare_seed123_alpha1/{condition_id}` |
| 13–18 | 2026 | Aynı sıra | `e5_rare_seed2026_alpha1/{condition_id}` |

İlk raw-off pilot PASS olmazsa sıra durur. Her koşuldan sonra manifest/state/checkpoint/metric integrity gate PASS olmadan sıradaki koşu başlatılmaz. Bu sıra ilk clean pilotu tek bir koşulda yapar; 18 koşunun tamamlanması için sonraki 17 koşu gereklidir.

## 10. Sonraki implementation aşamasının planı

1. **Dosyalar:** `src/clean_e5_runner.py`, `scripts/run_clean_e5.py`, `configs/e5_clean_rare_alpha1_reference.yaml`; testler için `tests/test_clean_e5_runner.py`. Mevcut E1–E3 runner'larını veya akademik makaleyi değiştirme.
2. **Config schema:** fixed rare-clean data, seeds `[42,123,2026]`, alpha 1, 3 clients, 3/3 participation, uniform aggregation, kernel/Nyström/SGD/round fixed values, C=1, δ=1e-5, epsilon allowlist `[0.5,1,2,5]`, six condition allowlist, `secure` RNG only for noisy arms, target-noise metadata. Config hash manifestte.
3. **CLI/fail closed:** explicit `--config --seed --condition --output`; default `--dry-run`; only `--execute` trains. Seed-condition-output allowlist exact; existing output reject; no legacy cache/checkpoint fallback.
4. **Privacy dispatch:** raw off -> no clip/no noise; clip only -> client `privacy_mode="clip"`; noisy arms -> client `privacy_mode="dp"`, `dp_randomness_mode="secure"`. Validate clip-only never calls Gaussian function and emits no ε/δ accounting. Do not relax generic `run_federated_experiment` restrictions; implement direct E5-only orchestration using existing client/server abstractions and checkpoint helper where safe.
5. **Data/map:** validate clean/E1 manifests, NPZ hashes, class order, split disjointness and source fingerprint; load seed-specific E1 transformer; use E3 alpha1 partition/map only after exact provenance equality. No test rows in preprocessing/map fitting or selection.
6. **Checkpoint:** E5-specific immutable round checkpoint with Windows unique temp, fsync/close/rename, file SHA-256 and state hash; fail on missing/corrupt hash. Persist selected and final-test state hashes separately and require equality.
7. **Artifact schema:** public aggregate metrics/config/mechanism/accounting/provenance; private diagnostics excluded by default. Optional ACL-restricted audit separation with explicit warning it is not DP-covered.
8. **Tests:** six condition dispatch matrix; clip-only-no-noise; sigma values and per-round budget; secure mode call; client participation and uniform weights; identical starting state/partition/map across arms; seed/condition/output rejection; artifact/hash/overlap; validation tie-break (Macro-F1→BA→earliest); no test before selection; no private metadata in public files; checkpoint persistence/hash/state equality; Windows multiple writes; permission error fail-closed; dry-run no outputs/training.
9. **Preflight:** all three seeds' 18 run preparations may be validated without creating outputs; dry-run never runs kernel or model fit, unless precomputed kernel/map provenance is explicitly verified input. One real pilot first: seed42 raw_off. Following each successful execution, validate and stop at first failed/partial condition.
10. **Regression:** focused E5 tests first, then full `pytest tests -q`; report actual counts and environment. No test count is assumed in this freeze report.

## 11. Önceden belirlenmiş teknik PASS kriterleri

E5 clean koşu yalnızca her run için aşağıdaki teknik kapılar geçerse COMPLETED sayılır; Macro-F1 yükselmesi şart değildir:

1. Clean artifact, source, config, E1 preprocessing ve split hashes eşleşir; overlap sıfırdır.
2. Dokuz sınıf sırası/metric definition sabittir.
3. Aynı seed'in altı koşusu aynı partition/client class supports, kernel, landmark/Nyström map ve başlangıç state fingerprint'ini kullanır.
4. Uniform weights gerçekten `[1/3,1/3,1/3]` olur; katılım her tur 3/3'tür.
5. `raw_off` clipping/noise olmadan, `clip_only` C=1 clipping/noise olmadan çalışır; clip-only Gaussian çağrısı ve privacy budget yazmaz.
6. Epsilon kolları clipping C=1, Gaussian secure RNG, doğru target ε/δ/sigma/per-round values ile çalışır; seeds/noise samples artifact'e düşmez.
7. Clipping sensitivity `2C`, five-round basic composition, no amplification manifestte tam ve doğru scope ile belirtilir.
8. Validation-only fixed-9 Macro-F1 → BA → earliest-round seçim; test daha sonra tek kez.
9. Checkpoint integrity, file SHA, provenance ve selected/final state hash equality doğrulanır.
10. Confusion matrix'ten fixed-9 Macro-F1/BA yeniden hesaplanır ve kaydedilenlerle tolerans içinde eşleşir.
11. Genel artifacts içinde raw/private client diagnostics yoktur; varsa erişimi sınırlandırılmış ayrı audit policy doğrulanır.
12. E5 raporu formal end-to-end DP, DP-SGD, secure aggregation veya privacy-attack kanıtı iddia etmez.

## 12. PASS / PARTIAL / FAIL değerlendirmesi

| Sınıf | Sayı | Bulgular |
|---|---:|---|
| PASS | 5 | Bilimsel soru daraltıldı; client update clip/noise kod yolu mevcut; clipping-only client dalında Gaussian çağrısı yok; hedef sigma/ε/δ ve basic composition kodla uyuşuyor; clean E3 alpha1 referans partition/artifact provenance mevcut. |
| PARTIAL | 7 | Clip-only genel federation runner üzerinden çalışmıyor; secure DP generic runner checkpoint'i reddediyor; E5'e özel orchestration gerekli; sampler implementation bağımsız formal audit edilmemiş; process isolation/secure aggregation yok; validation/test ve metadata muhasebe dışı; noise draw birebir tekrarlanamaz. |
| FAIL | 0 | Protokol tasarımı açısından başarısızlık yok. |
| IMPLEMENTATION NOT READY | — | Henüz clean E5 runner, test ve dry-run oluşturulmadı/çalıştırılmadı. |

### Nihai karar

**PROTOCOL FROZEN — YES.** Araştırma sorusu, altı condition, 18-fit plan, seed/data/partition/model seçimleri, metrics, accounting parameters, tie-breaker, storage/checkpoint ve PASS criteria tanımlandı.

**IMPLEMENTATION READINESS — NOT READY.** Henüz kod, tests, clean preflight ve E5 dry-runs yoktur. Protokolün frozen olması eğitim yetkilendirmesi değildir.

## 13. Sonraki uygulanabilir adım

Sonraki görev yalnızca dondurulmuş protokole göre **E5 clean runner ve test hazırlığı** olmalıdır: üç clean seed manifest/NPZ/E1 preprocessing ve E3 alpha1 partition/map fingerprints doğrulansın; E5-specific dispatch ve secure checkpoint mekanizması eklensin; testler ve tam regresyon çalıştırılsın; 18 koşu dry-run/readiness kontrolü yapılıp raporlansın. Bu rapordan sonra da gerçek eğitim ancak ayrı açık execute talebiyle başlatılmalıdır.

---

## İncelenen kaynaklar

- `E5_CLEAN_PRIVACY_SCIENTIFIC_SCOPE_REPORT.md`
- `QFL_IDS_E2_E9_SCIENTIFIC_VALIDATION_PLAN.md`
- `E3_CLEAN_NONIID_THREE_SEED_FOUR_ALPHA_RESULTS_REPORT.md`
- `E2_CLEAN_RARE_THREE_SEED_COMPARISON.md`
- `E4_CLEAN_AGGREGATION_READINESS_REPORT.md`
- `PAPER/QFL_IDS_SUBMISSION_FINAL.md`
- `src/federation.py`
- `scripts/run_e5_dp_pilot.py`
- `scripts/run_e5_dp_multiseed_utility.py`
- `scripts/run_e5_dp_security_audit.py`
- `tests/test_core.py`
- `tests/test_privacy_reproducibility.py`
- `configs/privacy_dp.yaml`
- `results/e5_dp_multiseed_utility_20261021/{results.json,REPORT.md,PRIVACY_POLICY.md}`
- `results/e5_dp_mechanism_diagnostic_seed42_alpha1_20261020/`
- `results/e5_dp_security_audit_seed42_alpha1_20261021/`
- `results/clean_data_validation/rare_class/seed_{42,123,2026}/manifest.json`
- `results/clean_revalidation/e1_rare_seed{42,123,2026}/run_manifest.json`
- `results/clean_revalidation/e3_rare_seed{42,123,2026}_alpha1/run_manifest.json`
