# E6 Clean Readout — Three Seeds × Five Readout Levels

## Durum ve kapsam

**E6 CLEAN: COMPLETED — 15/15 koşu, artifact/provenance PASS.** Üç seedin beş analitik measurement-readout bit-flip olasılığındaki clean Rare-Class sonuçları tamamlandı. Seed 42 `p_0` ve `p_0.001` koşuları salt okunur doğrulandı ve yeniden çalıştırılmadı. Kalan 13 koşu sırayla dry-run, tek execute ve artifact doğrulamasından geçti. FAILED/PARTIAL koşu yoktur.

Çalışma, dört kübitli fidelity circuit üzerinde analitik readout kanalının merkezi quantum-Nyström-SVC pipeline’ındaki gözlenen kernel ve utility davranışını ölçer. Finite-shot, gate depolarizing veya fiziksel donanım deneyi değildir.

## Frozen protokol

| Ayar | Değer |
| --- | --- |
| Veri | CICIoT2023 Rare-Class Clean |
| Seed / p | 42, 123, 2026 / 0, 0.001, 0.01, 0.05, 0.1 |
| Split | 600 / 1.000 / 5.000 train/validation/test |
| Özellik | 46 ham → E1 train-only preprocessing → 4 |
| Kernel | 4 ölçüm biti, 16 outcome, analitik bağımsız simetrik bit-flip |
| Landmark/Nyström | Seed başına aynı 16 synthetic landmark; p’ye özgü kernel/map |
| Model | Merkezi SVC, balanced, OVR; C={0.1, 1, 5, 10} |
| C seçimi | Validation Fixed-9 Macro-F1; eşitlikte küçük C; BA tie-break değildir |
| Stabilizasyon | `max(1e-10, 1e-8 × max(lambda_max, 0))` |
| Test | Seçim kilitlendikten sonra; model seçiminde kullanılmadı |

## Clean veri ve seed provenance

| Seed | Clean manifest SHA-256 | E1 preprocessing SHA-256 | Train NPZ SHA-256 | Validation NPZ SHA-256 | Test NPZ SHA-256 | Landmark SHA-256 | 64-row train subset SHA-256 |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| 42 | `974ea39c0640e9700eb15677a4fee2625258ff5231ee4fb7e5b47ef5c129db0f` | `eeb9e61955c470e70157e6cb5c5920f3bbefe00c56da22c2f344e2fc2f4d1644` | `3b6adc3338258001fb06beb9bfbae319d4cc04097de3b711a0b4977dcfe6bacb` | `d1518519627f0ed22aad28ce6b5204510ef0184b718bf89e212fc4ea49d18f44` | `3c3b39575b187d05f4c3249c6898d3c0565f3062651091f50fda45739545db92` | `d078b36491f2b3d632d44a15e76a408cb865a29a2b9fbd6a5adf16c9b0989ae9` | `740406dc933115abadc455725c6276bcc41ab7f200b1dffde8e1d4d523bd979e` |
| 123 | `ea163e7353ba13abc5d1ee486baa19b445c9ea580660474c9cc2013e954dc29d` | `fe9b5ee655c075f4c60dc7c6e3bbceabee59f27de1d7364694483cbeaf14b6d6` | `91bfaccc58a5f8f01ec59f088ab3e76078dfc97b11a3af211d4a7eec54677661` | `20da08e5513943b558695f7477dcc27b721ad3e33eb1277e275cb6450759662e` | `1293b6abb5ccd9e15afa86adf9da9f7c02d3a941b2a4ab6fac9480453a34ae44` | `552d4d14ba456851fb4b82f005c04cfc7ae9366b6ad39491d5e50fcd0ff688a8` | `888996a0b7f26e394db01bd735ea009a3178b3dfb8b54f324eda12d131a5d8d2` |
| 2026 | `ad842c3da5c30dff133cfca16321bae97227bf296c0ab43a22c723f3fd034778` | `db9ce7b6f2cb06526cd952855a75e8ef986788c800f5bdda4cab63d63bb7136d` | `b7c2f9682adc6830dfae001db9483c356febe9786fcf2c9a2a6f75047c8cfa62` | `96857f8ad72c52712c7417116d727105b1a1622b95b4c98b54b1416f56602a2d` | `f4ec10c7929df5597e779505e1fe78d3393e2af7a7e1bae0fdbf122fb6d09046` | `108944430212bdca8e52c1fbebcf1a842bab692fd1bf6c7aaad49b5cf1d37b9f` | `5d772fd27bbac9ee71df0ae2a7aff8809a996799edc3829c89e530a996bafcfb` |

Her koşuda clean data ve preprocessing hash’leri, split overlap=0, sabit sınıf sırası, train-only preprocessing ve test dışı model seçimi doğrulandı. Aynı seed içindeki beş koşuda veri, preprocessing, landmark ve diagnostic subset kimlikleri sabit kaldı. Kernel identity, Kmm, Nyström transform ve cache identity p’ye özgüydü.

## 15 koşunun test sonuçları

| Seed | p | Fixed-9 Macro-F1 | Balanced Accuracy | Accuracy | Weighted-F1 | Selected C | Rank | Train Gram eff. rank | Approx. error | Runtime (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0 | 0.146114 | 0.267131 | 0.155000 | 0.080956 | 5 | 16 | 1.5322 | 0.3527 | 4.82 |
| 42 | .001 | 0.146199 | 0.267171 | 0.155200 | 0.081357 | 5 | 16 | 1.5318 | 0.3524 | 6.69 |
| 42 | .01 | 0.146164 | 0.266618 | 0.155000 | 0.080647 | 5 | 16 | 1.5285 | 0.3493 | 5.78 |
| 42 | .05 | 0.150025 | 0.270189 | 0.155800 | 0.081708 | 5 | 16 | 1.5140 | 0.3342 | 7.40 |
| 42 | .1 | 0.149161 | 0.271242 | 0.155200 | 0.078824 | 5 | 16 | 1.4962 | 0.3123 | 8.69 |
| 123 | 0 | 0.166978 | 0.286628 | 0.172600 | 0.086237 | 5 | 16 | 1.5485 | 0.4266 | 8.38 |
| 123 | .001 | 0.166978 | 0.286628 | 0.172600 | 0.086237 | 5 | 16 | 1.5481 | 0.4263 | 5.87 |
| 123 | .01 | 0.170237 | 0.286249 | 0.175200 | 0.088935 | 10 | 16 | 1.5444 | 0.4238 | 5.52 |
| 123 | .05 | 0.165781 | 0.286108 | 0.169600 | 0.084641 | 5 | 16 | 1.5275 | 0.4113 | 6.65 |
| 123 | .1 | 0.162494 | 0.284402 | 0.166400 | 0.081851 | 5 | 16 | 1.5052 | 0.3926 | 5.95 |
| 2026 | 0 | 0.228466 | 0.275707 | 0.618600 | 0.557209 | 5 | 16 | 1.9531 | 0.6452 | 5.83 |
| 2026 | .001 | 0.228806 | 0.275890 | 0.618600 | 0.557434 | 5 | 16 | 1.9521 | 0.6448 | 6.19 |
| 2026 | .01 | 0.218111 | 0.260219 | 0.595400 | 0.540363 | 10 | 16 | 1.9425 | 0.6418 | 6.16 |
| 2026 | .05 | 0.220224 | 0.266577 | 0.611800 | 0.545819 | 10 | 16 | 1.8970 | 0.6263 | 5.79 |
| 2026 | .1 | 0.215393 | 0.265738 | 0.612800 | 0.542123 | 10 | 16 | 1.8334 | 0.6018 | 5.51 |

### Seed ortalaması ± örnek SD (ddof=1)

| p | Macro-F1 | Balanced Accuracy | Accuracy | Weighted-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.180520 ± 0.042813 | 0.276489 ± 0.009772 | 0.315400 ± 0.267191 | 0.241467 ± 0.274077 |
| .001 | 0.180661 ± 0.042970 | 0.276563 ± 0.009746 | 0.315467 ± 0.267075 | 0.241676 ± 0.273933 |
| .01 | 0.178171 ± 0.036624 | 0.271029 ± 0.013564 | 0.308533 ± 0.254276 | 0.236648 ± 0.265583 |
| .05 | 0.178677 ± 0.036833 | 0.274291 ± 0.010391 | 0.312400 ± 0.263226 | 0.237389 ± 0.267944 |
| .1 | 0.175683 ± 0.035030 | 0.273794 ± 0.009590 | 0.311467 ± 0.265760 | 0.234266 ± 0.268492 |

Üç seed aynı CICIoT2023 kaynak havuzundan türetildiği için ortalama/SD yalnızca betimseldir; bağımsız veri kümeleri veya anlamlılık testi değildir.

## Eşleştirilmiş p − p=0 farkları

| p | Δ Macro-F1 (42 / 123 / 2026) | Ortalama ± SD | Δ BA (42 / 123 / 2026) | Ortalama ± SD |
| ---: | --- | ---: | --- | ---: |
| .001 | +0.000084, 0.000000, +0.000340 | +0.000141 ± 0.000177 | +0.000039, 0.000000, +0.000182 | +0.000074 ± 0.000096 |
| .01 | +0.000049, +0.003259, −0.010355 | −0.002349 ± 0.007117 | −0.000513, −0.000380, −0.015488 | −0.005460 ± 0.008684 |
| .05 | +0.003911, −0.001198, −0.008242 | −0.001843 ± 0.006102 | +0.003058, −0.000520, −0.009130 | −0.002197 ± 0.006264 |
| .1 | +0.003046, −0.004484, −0.013073 | −0.004837 ± 0.008065 | +0.004111, −0.002226, −0.009970 | −0.002695 ± 0.007052 |

## Kernel ve Nyström diagnostikleri

Her p için Kmm diagonal yaklaşık `(1-p)^4` değerine düştü; p>0 diagonal 1’e normalize edilmedi. 15 koşunun tamamında Kmm negative eigenvalue sayısı 0, retained rank 16 ve sonlu değer kontrolü PASS idi. Frozen eigenvalue eşiği değişmedi. Kmm spektrumu ve condition number p ile değişti. Train Gram entropy effective rank ve 64-row approximation error tabloda görülmektedir; approximation error sınıflandırma hatası değildir.

| p | Kmm diagonal | Kmm λmin aralığı (seedler) | Kmm λmax aralığı | Condition number aralığı | Mean train Gram eff. rank | Approx. error mean ± SD |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.000000 | 0.1114–0.2282 | 3.1301–4.6289 | 16.73–41.55 | 1.6779 | 0.4748 ± 0.1521 |
| .001 | 0.996006 | 0.1109–0.2271 | 3.1216–4.6154 | 16.76–41.62 | 1.6773 | 0.4745 ± 0.1521 |
| .01 | 0.960596 | 0.1064–0.2177 | 3.0467–4.4955 | 17.07–42.27 | 1.6718 | 0.4716 ± 0.1520 |
| .05 | 0.814506 | 0.0877–0.1787 | 2.7365–3.9953 | 18.71–45.55 | 1.6462 | 0.4573 ± 0.1513 |
| .1 | 0.656100 | 0.0678–0.1367 | 2.3970–3.4397 | 21.47–50.75 | 1.6116 | 0.4356 ± 0.1495 |

Aynı deterministic 64-row **train-only** subset üzerinde exact raw diagnostic kernel yeniden hesaplandı. Tüm 15 koşuda symmetry error 0; minimum eigenvalue yaklaşık `−2.3e−15` ile `−9.8e−15` aralığında, `<−1e−8` eigenvalue sayısı 0’dı. Bu altküme sonuçları full raw 600×600 Gram PSD iddiası değildir. Nyström feature Gram’ın PSD oluşu ham kernel’in PSD kanıtı değildir.

## Sınıf bazlı sonuçlar

Sabit sınıf sırası: Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware. Aşağıdaki her hücre üç seed üzerinden ortalama `Precision / Recall / F1` değeridir.

| Sınıf | p=0 | p=.001 | p=.01 | p=.05 | p=.1 |
| --- | --- | --- | --- | --- | --- |
| Benign | .267/.400/.317 | .267/.400/.317 | .271/.400/.320 | .274/.407/.324 | .271/.417/.326 |
| DDoS | .503/.321/.288 | .509/.321/.288 | .566/.313/.285 | .543/.322/.287 | .420/.323/.284 |
| DoS | .231/.707/.226 | .231/.708/.227 | .150/.672/.174 | .158/.675/.177 | .156/.675/.175 |
| Mirai | .091/.003/.006 | .091/.003/.006 | .140/.020/.028 | .147/.010/.018 | .153/.006/.011 |
| Recon | .275/.040/.068 | .275/.040/.068 | .274/.044/.074 | .269/.044/.073 | .253/.040/.065 |
| Spoofing | .311/.053/.086 | .309/.053/.086 | .306/.068/.106 | .357/.070/.112 | .298/.057/.092 |
| Web | .390/.449/.411 | .390/.449/.411 | .386/.453/.410 | .388/.427/.402 | .396/.425/.405 |
| BruteForce | .089/.427/.146 | .089/.427/.146 | .086/.393/.140 | .087/.433/.145 | .087/.440/.144 |
| Malware | .074/.087/.077 | .074/.087/.077 | .063/.076/.068 | .068/.080/.071 | .094/.083/.079 |

Confusion-matrix from each run was independently used to recompute Accuracy, Balanced Accuracy, Fixed-9 Macro-F1 and Weighted-F1; all matched stored metrics within tolerance. The following counts show DDoS→DoS confusion and Mirai detection across each seed/condition; complete matrices remain in the per-run `results.json` artifacts.

| Seed | p | DDoS→DoS, p0 / p.001 / p.01 / p.05 / p.1 | Mirai recall trend, p0 / p.001 / p.01 / p.05 / p.1 |
| ---: | --- | --- | --- |
| 42 | Five levels | 2783 / 2782 / 2784 / 2794 / 2802 | 0 / 0 / 0 / 0 / 0 correct |
| 123 | Five levels | 2789 / 2789 / 2785 / 2790 / 2793 | 3 / 3 / 3 / 3 / 3 correct |
| 2026 | Five levels | 86 / 87 / 52 / 56 / 54 | 0 / 0 / 15 / 6 / 2 correct |

Class-collapse behavior and low-support class uncertainty should not be hidden by averages. Rare-Class quota is not natural attack prevalence.

## Estimator, cache and output integrity

For all 15 conditions: run manifest is COMPLETED; results and estimator file hashes match manifest; persisted estimator-state hash matches both selected and final-test hashes; test was excluded from C selection; historical cache use is false; output paths are seed/condition-specific and existing outputs were not overwritten or resumed. Each run stores `results.json`, `run_manifest.json`, and `selected_estimator.pkl`. The model pickle contains fitted parameters and should be treated as a restricted artifact. Communication bytes do not apply to this centralized SVC; runtime is a local execution and peak memory was not recorded.

## Bilimsel yorum ve iddia sınırları

- Macro-F1 and BA did not change monotonically with p. Paired p−p0 differences vary by seed; the small three-seed SD is descriptive only.
- Validation-selected C changes for some seed/p pairs. Therefore the observed test differences combine readout changes with the frozen validation-controlled model-selection response; they are not isolated fixed-C kernel effects.
- Kernel diagnostic trends do not establish a causal or guaranteed relationship with classifier performance. A single noise realization per seed/condition does not identify noise-draw variance.
- Historical E6 uses old split/map artifacts and was not merged with clean results. E1 QKSVM/RBF-SVM and E2 Nyström-SVC are different pipelines and are contextual only.
- E6 supports only observed kernel/utility behavior for this analytic measurement-readout channel and pipeline. It does not show physical QPU/NISQ or gate-noise robustness, finite-shot resilience, quantum advantage, federated noise robustness, or a privacy guarantee.
- If RQ4 is retained, narrow it to “observed kernel and centralized Nyström-SVC utility under tested analytic measurement-readout bit-flip probabilities on the specified four-qubit fidelity kernel.” E7–E9 remain deferred; none were started.

## Nihai karar

**E6 CLEAN: COMPLETED / PASS (15/15).** The clean evidence for RQ4 is descriptive and limited to the frozen analytical readout protocol; broader hardware/NISQ robustness claims are unsupported.
