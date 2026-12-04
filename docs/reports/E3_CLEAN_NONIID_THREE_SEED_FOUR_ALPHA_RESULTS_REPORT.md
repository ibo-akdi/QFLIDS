# E3 Clean Non-IID: Three-Seed, Four-Alpha Results

**Status: COMPLETED — 12/12 seed–alpha conditions; 24/24 aggregation arms.** The previously completed pilot and seven other completed conditions were treated as read-only. This task ran four missing seed-2026 conditions sequentially. The original failed seed-2026/α=0.1 archive remains untouched; Attempt02 is the completed condition used here. No condition was resumed or retried. All required artifact, metric, partition, and checkpoint checks passed.

## 1. Scope and protocol

This controlled clean revalidation uses the CICIoT2023 Rare-Class Clean protocol: 600 training, 1,000 validation, and 5,000 test rows; 46 source features; train-only preprocessing to four PCA components; three software-simulated clients; class-wise Dirichlet partitioning; seeds 42, 123, and 2026; and α values 0.1, 0.5, 1.0, and 10.0. Each seed–alpha condition compares `fed_sample` and `fed_class_noise`. The arms share the same condition-specific partition, synthetic landmarks, Nyström transform, and initial model state. Other fixed settings are rank 16, kernel subsample cap 64, SGD, Crammer–Singer multiclass optimization, three local epochs, learning rate 0.20, regularization 0.20, five maximum rounds, and validation-only checkpoint selection (fixed-nine-class Macro-F1, then validation Balanced Accuracy, then earlier round tie-break). Test data are evaluated after selection only. Every condition records config SHA-256 `fa220505034e86b8ddb160a13452672ddbc410814daad9c2de97acc304246aa5`.

The rare-class quota sample is not natural CICIoT2023 prevalence. The three seeds are resamples from the same source data pool, not three independent datasets. α=10.0 is still a Dirichlet partition and is not an IID condition.

## 2. Completion and protocol validation

| Seed | α | Result directory | Status | Client sizes | Partition fingerprint (SHA-256) |
|---:|---:|---|---|---|---|
| 42 | 0.1 | `results/clean_revalidation/e3_rare_seed42_alpha0.1` | COMPLETED | 318 / 169 / 113 | `48312b81657f18dca8a7c741636bfdc0ff482b17c9944f9b3053c1be368b182a` |
| 42 | 0.5 | `results/clean_revalidation/e3_rare_seed42_alpha0.5` | COMPLETED | 284 / 228 / 88 | `63b747e6dac43587599080d12294f40cae0ee182070b27c13df3c65da3b9bc50` |
| 42 | 1 | `results/clean_revalidation/e3_rare_seed42_alpha1` | COMPLETED | 103 / 215 / 282 | `b397a5a0c2159a176cddcb326ba0f2d718702d4cdcc75087c905aa5cea2fc7e3` |
| 42 | 10 | `results/clean_revalidation/e3_rare_seed42_alpha10` | COMPLETED | 226 / 181 / 193 | `3d63743a7e77cbfc637ac0e968d01c2f41a10c1409e7359086a003f9598b3962` |
| 123 | 0.1 | `results/clean_revalidation/e3_rare_seed123_alpha0.1` | COMPLETED | 121 / 31 / 448 | `0b9e4a1eda6485429ec7d646a00cba75b189988ad5b0a8d0fc09376f265dd22f` |
| 123 | 0.5 | `results/clean_revalidation/e3_rare_seed123_alpha0.5` | COMPLETED | 236 / 73 / 291 | `20767001278dead886d4ce213193d91a7147452bde52d97f8113ca5192f4af77` |
| 123 | 1 | `results/clean_revalidation/e3_rare_seed123_alpha1` | COMPLETED | 162 / 359 / 79 | `870f115855f775945af8dc5d6667e40d6401523ae7b6e01b8518a4cf15dda53d` |
| 123 | 10 | `results/clean_revalidation/e3_rare_seed123_alpha10` | COMPLETED | 163 / 190 / 247 | `0fd834d3036926a25323c61b340c1374c87449e0badfa3ed8920a430294c7c53` |
| 2026 | 0.1 | `results/clean_revalidation/e3_rare_seed2026_alpha0.1_attempt02` | COMPLETED | 104 / 18 / 478 | `0375aa9e11d6e9bc1a78a5a23789a4179f36b63342dc65a9a74ea2860c44108d` |
| 2026 | 0.5 | `results/clean_revalidation/e3_rare_seed2026_alpha0.5` | COMPLETED | 58 / 119 / 423 | `b613dce1caad4b05bde1536a81b22fa3909688bdcdcdae9eaaae4cb73fd8938b` |
| 2026 | 1 | `results/clean_revalidation/e3_rare_seed2026_alpha1` | COMPLETED | 292 / 162 / 146 | `7747bf960c23e410daa94179d3d22a2194b3b7aeec53752c2d9024b7b1130e88` |
| 2026 | 10 | `results/clean_revalidation/e3_rare_seed2026_alpha10` | COMPLETED | 311 / 154 / 135 | `7435182aad8ee040f4215be6f4dd9b2bc869d0a458390f19ee97c964d75c71af` |

For all 12 conditions the root manifest reports `COMPLETED`, matching seed/alpha and config fingerprint; all 600 train rows are assigned exactly once, with no legacy cache use and `test_used_for_checkpoint_selection=false`. Clean data and source fingerprints and preprocessing hash are stored in each run manifest. Within each seed, preprocessing, landmark, Nyström-map, and initial-state fingerprints remain fixed across alpha; within each seed–alpha pair, both aggregation arms share partition, landmark, Nyström-map, and initial-state provenance. All 24 confusion matrices are 9×9 and sum to 5,000; their recomputed fixed-9 Macro-F1 and Balanced Accuracy match stored values within 1e-10.

Fixed label order in every table: Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware.

## 3. Realized client heterogeneity

The report uses partition manifest measurements. Weighted normalized entropy is the sample-weighted mean of client class entropy normalized by `log(9)`. Weighted JSD is the sample-weighted Jensen–Shannon divergence of each client distribution against the global training distribution, in nats. Client-size CV is the recorded standard deviation-to-mean ratio. Missing pairs count client/class combinations with no local support.

| Seed | α | Client sizes | Weighted normalized entropy | Weighted JSD (nats) | Size CV | Missing client–class pairs |
|---:|---:|---|---:|---:|---:|---:|
| 42 | 0.1 | 318 / 169 / 113 | 0.4302 | 0.142556 | 0.4326 | 9 |
| 42 | 0.5 | 284 / 228 / 88 | 0.5190 | 0.078502 | 0.4121 | 3 |
| 42 | 1 | 103 / 215 / 282 | 0.5863 | 0.035792 | 0.3692 | 1 |
| 42 | 10 | 226 / 181 / 193 | 0.6437 | 0.003995 | 0.0951 | 0 |
| 123 | 0.1 | 121 / 31 / 448 | 0.3896 | 0.149771 | 0.8959 | 10 |
| 123 | 0.5 | 236 / 73 / 291 | 0.6063 | 0.025498 | 0.4628 | 2 |
| 123 | 1 | 162 / 359 / 79 | 0.5784 | 0.039705 | 0.5871 | 1 |
| 123 | 10 | 163 / 190 / 247 | 0.6361 | 0.008313 | 0.1751 | 0 |
| 2026 | 0.1 | 104 / 18 / 478 | 0.4200 | 0.135192 | 0.9984 | 11 |
| 2026 | 0.5 | 58 / 119 / 423 | 0.5291 | 0.066841 | 0.7982 | 3 |
| 2026 | 1 | 292 / 162 / 146 | 0.4917 | 0.099292 | 0.3269 | 1 |
| 2026 | 10 | 311 / 154 / 135 | 0.6292 | 0.011842 | 0.3944 | 0 |

JSD is often lower at larger α in these observations, but the ordering is not strictly monotonic for every seed (e.g., seed 123 α=0.5 JSD is below α=1.0; seed 2026 α=1.0 exceeds α=0.5). α is the partition sampling parameter; JSD, entropy, and size CV describe the realized sample. These twelve draws do not establish a monotonic or causal alpha–heterogeneity or heterogeneity–performance law.

### Client class supports

Each vector lists supports in the fixed class order above; zero indicates an absent client-class pair, not an imputed sample.

| Seed | α | Client 0 | Client 1 | Client 2 |
|---:|---:|---|---|---|
| 42 | 0.1 | `9/241/0/0/0/19/49/0/0` | `0/114/26/12/0/0/0/8/9` | `1/1/38/18/50/1/1/2/1` |
| 42 | 0.5 | `8/189/10/4/3/15/48/0/7` | `0/163/26/23/10/3/0/2/1` | `2/4/28/3/37/2/2/8/2` |
| 42 | 1 | `3/24/26/19/9/14/3/0/5` | `6/163/13/3/5/4/16/1/4` | `1/169/25/8/36/2/31/9/1` |
| 42 | 10 | `3/134/26/17/16/4/20/4/2` | `3/113/22/6/10/5/15/3/4` | `4/109/16/7/24/11/15/3/4` |
| 123 | 0.1 | `4/5/63/0/45/0/0/4/0` | `0/0/0/0/3/19/0/0/9` | `6/351/1/30/2/1/50/6/1` |
| 123 | 0.5 | `4/96/43/5/29/7/36/7/9` | `1/39/7/6/11/5/4/0/0` | `5/221/14/19/10/8/10/3/1` |
| 123 | 1 | `8/53/9/10/28/13/32/1/8` | `0/272/32/17/15/4/17/1/1` | `2/31/23/3/7/3/1/8/1` |
| 123 | 10 | `2/73/24/11/23/5/19/2/4` | `4/107/24/9/16/6/18/4/2` | `4/176/16/10/11/9/13/4/4` |
| 2026 | 0.1 | `0/0/63/29/1/0/0/2/9` | `9/0/0/0/0/0/9/0/0` | `1/356/1/1/49/20/41/8/1` |
| 2026 | 0.5 | `1/0/8/0/2/4/35/6/2` | `8/46/3/17/32/5/4/0/4` | `1/310/53/13/16/11/11/4/4` |
| 2026 | 1 | `5/247/5/14/8/4/2/2/5` | `0/4/56/12/34/12/35/7/2` | `5/105/3/4/8/4/13/1/3` |
| 2026 | 10 | `2/222/27/13/18/6/17/3/3` | `3/71/28/11/14/7/12/4/4` | `5/63/9/6/18/7/21/3/3` |

The smallest clients include 18 rows (seed 2026, α=0.1), 31 rows (seed 123, α=0.1), and 58 rows (seed 2026, α=0.5). The kernel/gradient subsample cap of 64 does not create additional samples: the 18- and 58-row clients used at most their available unique rows, as shown by round-level sampling records. No oversampling, IID fallback, or artificial class completion was introduced. Small local samples and missing classes can make local gradients less representative, but this study does not isolate their individual causal contribution.

## 4. Test performance by seed and alpha

The primary outcome is fixed-nine-class Macro-F1, with absent predicted classes assigned zero contribution. Balanced Accuracy is mean class recall; the test split supports all nine classes.

| Seed | α | fed_sample Macro-F1 | fed_class_noise Macro-F1 | fed_sample BA | fed_class_noise BA | fed_sample Accuracy | fed_class_noise Accuracy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.1 | 0.129630 | 0.130083 | 0.198215 | 0.199326 | 0.587600 | 0.588000 |
| 42 | 0.5 | 0.193571 | 0.162235 | 0.224113 | 0.227405 | 0.575600 | 0.510200 |
| 42 | 1 | 0.119891 | 0.121848 | 0.228580 | 0.229352 | 0.156600 | 0.157400 |
| 42 | 10 | 0.132954 | 0.131996 | 0.214003 | 0.212721 | 0.177600 | 0.176600 |
| 123 | 0.1 | 0.163915 | 0.171002 | 0.210366 | 0.217627 | 0.608800 | 0.611400 |
| 123 | 0.5 | 0.247195 | 0.231968 | 0.292131 | 0.263052 | 0.586000 | 0.582400 |
| 123 | 1 | 0.114242 | 0.109977 | 0.215417 | 0.216126 | 0.162800 | 0.151200 |
| 123 | 10 | 0.169340 | 0.170776 | 0.258211 | 0.260289 | 0.189800 | 0.189800 |
| 2026 | 0.1 | 0.095677 | 0.094828 | 0.249350 | 0.226319 | 0.107600 | 0.104000 |
| 2026 | 0.5 | 0.116395 | 0.114970 | 0.229790 | 0.228081 | 0.152600 | 0.152600 |
| 2026 | 1 | 0.125897 | 0.135125 | 0.247053 | 0.255344 | 0.142400 | 0.146800 |
| 2026 | 10 | 0.133929 | 0.133386 | 0.241965 | 0.241521 | 0.126600 | 0.126200 |

### Alpha-level mean ± sample standard deviation

Sample SD uses `ddof=1` over the three seed-specific scores. These are descriptive statistics; seeds resample a common source pool and are not independent datasets.

| α | Aggregation | Macro-F1 mean ± SD | Balanced Accuracy mean ± SD |
|---:|---|---:|---:|
| 0.1 | `fed_sample` | 0.1297 ± 0.0341 | 0.2193 ± 0.0267 |
| 0.1 | `fed_class_noise` | 0.1320 ± 0.0381 | 0.2144 ± 0.0138 |
| 0.5 | `fed_sample` | 0.1857 ± 0.0658 | 0.2487 ± 0.0377 |
| 0.5 | `fed_class_noise` | 0.1697 ± 0.0589 | 0.2395 ± 0.0204 |
| 1 | `fed_sample` | 0.1200 ± 0.0058 | 0.2304 ± 0.0159 |
| 1 | `fed_class_noise` | 0.1223 ± 0.0126 | 0.2336 ± 0.0200 |
| 10 | `fed_sample` | 0.1454 ± 0.0207 | 0.2381 ± 0.0224 |
| 10 | `fed_class_noise` | 0.1454 ± 0.0220 | 0.2382 ± 0.0240 |

### Paired aggregation differences

Each difference is computed within a matched seed–alpha condition as `fed_class_noise − fed_sample`.

| α | Δ Macro-F1: seed 42 | seed 123 | seed 2026 | Mean Δ Macro-F1 ± SD | Δ BA: seed 42 | seed 123 | seed 2026 | Mean Δ BA ± SD |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | +0.000454 | +0.007087 | -0.000849 | +0.002231 ± 0.004256 | +0.001111 | +0.007262 | -0.023031 | -0.004886 ± 0.016012 |
| 0.5 | -0.031336 | -0.015227 | -0.001425 | -0.015996 ± 0.014970 | +0.003292 | -0.029080 | -0.001709 | -0.009165 ± 0.017427 |
| 1 | +0.001957 | -0.004266 | +0.009228 | +0.002307 ± 0.006754 | +0.000771 | +0.000709 | +0.008291 | +0.003257 ± 0.004360 |
| 10 | -0.000958 | +0.001436 | -0.000543 | -0.000022 ± 0.001279 | -0.001282 | +0.002078 | -0.000444 | +0.000117 ± 0.001749 |

Across seed–alpha cells, paired differences change sign; neither aggregation consistently wins. Small score differences do not establish equivalence or superiority.

## 5. Class-level recall and confusion behavior

Test support is the same across these rare-class artifacts: Benign 100, DDoS 2,825, DoS 501, Mirai 300, Recon 453, Spoofing 200, Web 433, BruteForce 100, Malware 88. The table focuses on the requested attack classes; the full Precision/Recall/F1 and confusion matrices are in each `results.json` / method `test_metrics.json`.

| Seed | α | Method | DDoS R | DoS R | Mirai R | Web R | BruteForce R | Malware R |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | 0.1 | `fed_sample` | 0.9989 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 42 | 0.1 | `fed_class_noise` | 0.9989 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 42 | 0.5 | `fed_sample` | 0.8984 | 0.2196 | 0.0100 | 0.0000 | 0.0000 | 0.3636 |
| 42 | 0.5 | `fed_class_noise` | 0.7996 | 0.2834 | 0.0100 | 0.0000 | 0.0000 | 0.5000 |
| 42 | 1 | `fed_sample` | 0.0166 | 0.8962 | 0.1833 | 0.0115 | 0.0000 | 0.4886 |
| 42 | 1 | `fed_class_noise` | 0.0191 | 0.8822 | 0.1967 | 0.0139 | 0.0000 | 0.4886 |
| 42 | 10 | `fed_sample` | 0.0860 | 0.7006 | 0.1800 | 0.0069 | 0.4800 | 0.0000 |
| 42 | 10 | `fed_class_noise` | 0.0857 | 0.7006 | 0.1733 | 0.0046 | 0.4800 | 0.0000 |
| 123 | 0.1 | `fed_sample` | 0.9912 | 0.0020 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 123 | 0.1 | `fed_class_noise` | 0.9915 | 0.0020 | 0.0000 | 0.0000 | 0.0100 | 0.0000 |
| 123 | 0.5 | `fed_sample` | 0.8304 | 0.5808 | 0.0133 | 0.3857 | 0.0700 | 0.0000 |
| 123 | 0.5 | `fed_class_noise` | 0.8853 | 0.2355 | 0.0133 | 0.3141 | 0.0700 | 0.0000 |
| 123 | 1 | `fed_sample` | 0.0057 | 0.9860 | 0.0000 | 0.4527 | 0.0000 | 0.0682 |
| 123 | 1 | `fed_class_noise` | 0.0025 | 0.9920 | 0.0000 | 0.3672 | 0.0000 | 0.2614 |
| 123 | 10 | `fed_sample` | 0.1299 | 0.0719 | 0.8100 | 0.4688 | 0.3900 | 0.0568 |
| 123 | 10 | `fed_class_noise` | 0.1299 | 0.0679 | 0.8100 | 0.4665 | 0.3900 | 0.0568 |
| 2026 | 0.1 | `fed_sample` | 0.0000 | 0.2595 | 0.9700 | 0.0000 | 0.4500 | 0.4773 |
| 2026 | 0.1 | `fed_class_noise` | 0.0000 | 0.2495 | 0.9767 | 0.0000 | 0.0500 | 0.4773 |
| 2026 | 0.5 | `fed_sample` | 0.0000 | 0.9980 | 0.0000 | 0.4273 | 0.0000 | 0.3864 |
| 2026 | 0.5 | `fed_class_noise` | 0.0000 | 0.9980 | 0.0000 | 0.4319 | 0.0000 | 0.3864 |
| 2026 | 1 | `fed_sample` | 0.0301 | 0.1098 | 0.9833 | 0.4342 | 0.5300 | 0.0114 |
| 2026 | 1 | `fed_class_noise` | 0.0241 | 0.1876 | 0.9833 | 0.4342 | 0.5300 | 0.0114 |
| 2026 | 10 | `fed_sample` | 0.0004 | 0.1916 | 0.9833 | 0.0300 | 0.4300 | 0.0114 |
| 2026 | 10 | `fed_class_noise` | 0.0004 | 0.1876 | 0.9833 | 0.0300 | 0.4300 | 0.0114 |

The fixed confusion-matrix class order is the one stated above; rows are true classes and columns predicted classes. Across partitions, minority-class recall and the dominant-class error path vary. This is consistent with sensitivity to the realized sample/partition but does not identify a causal mechanism. Malware and BruteForce supports (88 and 100) are limited, so their rates have substantial finite-sample uncertainty.

### Correction to the seed-42, α=0.1 pilot narrative

The pilot report prose says that 298 Mirai examples were predicted as Benign. The saved Mirai row is `[0, 298, 0, 0, 0, 2, 0, 0, 0]` in the fixed class order. The correct interpretation is **298 Mirai rows predicted as DDoS, two as Spoofing, and zero as Benign**. The pilot artifact was not edited; this correction is made in the present consolidated report.

## 6. Checkpoint, round, and cost records

Every arm selected its checkpoint using validation only. Selected rounds were not always round 5: seed 42 selected rounds 1 and 2 at α=0.5, round 4 for fed_sample and round 5 for fed_class_noise at α=1.0; seed 123 selected round 4 for both methods at α=1.0; all other arms selected round 5. Every recorded round has effective Nyström rank 16, and recorded aggregation weights normalize to one. For each method, the checkpoint file path and full SHA-256 match the recorded value; selected and final-test model-state hashes and the equality flag match. The paired methods share partition, landmark, Nyström-transform, and initial-state provenance. Test metrics are post-selection only.

| Seed | α | Method | Selected round | Validation Macro-F1 | Validation BA | Runtime (s) | Communication bytes |
|---:|---:|---|---:|---:|---:|---:|---:|
| 42 | 0.1 | `fed_sample` | 5 | 0.120098 | 0.177778 | 39.983 | 101396 |
| 42 | 0.1 | `fed_class_noise` | 5 | 0.122193 | 0.178889 | 46.011 | 101396 |
| 42 | 0.5 | `fed_sample` | 1 | 0.190358 | 0.219725 | 45.924 | 101436 |
| 42 | 0.5 | `fed_class_noise` | 2 | 0.156371 | 0.232495 | 45.615 | 101436 |
| 42 | 1 | `fed_sample` | 4 | 0.141781 | 0.238217 | 43.698 | 101621 |
| 42 | 1 | `fed_class_noise` | 5 | 0.148220 | 0.240500 | 43.480 | 101621 |
| 42 | 10 | `fed_sample` | 5 | 0.153944 | 0.222826 | 44.083 | 101581 |
| 42 | 10 | `fed_class_noise` | 5 | 0.153590 | 0.222767 | 35.302 | 101581 |
| 123 | 0.1 | `fed_sample` | 5 | 0.177442 | 0.230094 | 48.413 | 101311 |
| 123 | 0.1 | `fed_class_noise` | 5 | 0.184883 | 0.238427 | 41.438 | 101311 |
| 123 | 0.5 | `fed_sample` | 5 | 0.241726 | 0.285241 | 45.340 | 101801 |
| 123 | 0.5 | `fed_class_noise` | 5 | 0.220692 | 0.246444 | 41.675 | 101801 |
| 123 | 1 | `fed_sample` | 4 | 0.107393 | 0.207839 | 40.502 | 101626 |
| 123 | 1 | `fed_class_noise` | 4 | 0.105794 | 0.218333 | 40.486 | 101626 |
| 123 | 10 | `fed_sample` | 5 | 0.144416 | 0.239600 | 40.729 | 101646 |
| 123 | 10 | `fed_class_noise` | 5 | 0.144258 | 0.239600 | 41.156 | 101646 |
| 2026 | 0.1 | `fed_sample` | 5 | 0.075773 | 0.234968 | 40.708 | 101306 |
| 2026 | 0.1 | `fed_class_noise` | 5 | 0.096066 | 0.229342 | 41.497 | 101306 |
| 2026 | 0.5 | `fed_sample` | 5 | 0.138149 | 0.257222 | 42.169 | 101496 |
| 2026 | 0.5 | `fed_class_noise` | 5 | 0.140944 | 0.258333 | 41.294 | 101496 |
| 2026 | 1 | `fed_sample` | 5 | 0.131969 | 0.258768 | 40.197 | 101591 |
| 2026 | 1 | `fed_class_noise` | 5 | 0.134215 | 0.261368 | 32.637 | 101591 |
| 2026 | 10 | `fed_sample` | 5 | 0.111155 | 0.219685 | 29.593 | 101706 |
| 2026 | 10 | `fed_class_noise` | 5 | 0.110876 | 0.219685 | 39.137 | 101706 |

Runtime is software-reported per-arm duration and depends on this host. Communication bytes are serialized payload accounting in a single-process simulation, not real network traffic, latency, or edge-device cost. Checkpoint persistence evolved during the 12-condition execution: older seed 42/123 and initial seed-42 pilot outputs retain their original schema; new seed-2026 runs use immutable round-specific selected checkpoints. All files were verified against their own recorded hashes; historical outputs were left unchanged.

## 7. E2 IID reference

The following is a descriptive comparison with the clean E2 Rare-Class IID values from `E2_CLEAN_RARE_THREE_SEED_COMPARISON.md`. E2 and E3 differ in client allocation; that also changes local class support, client size, and local subsampling. E3 α=10 remains a Dirichlet sample, not IID, and E3 did not rerun the centralized Nyström SVC. Therefore these contrasts do not isolate a single causal mechanism.

| Seed | Method | E2 IID F1 | E3 α=.1 F1 | E3 α=.5 F1 | E3 α=1 F1 | E3 α=10 F1 | E2 IID BA | E3 α=.1 BA | E3 α=.5 BA | E3 α=1 BA | E3 α=10 BA |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | `fed_sample` | 0.094912 | 0.129630 | 0.193571 | 0.119891 | 0.132954 | 0.230625 | 0.198215 | 0.224113 | 0.228580 | 0.214003 |
| 42 | `fed_class_noise` | 0.094484 | 0.130083 | 0.162235 | 0.121848 | 0.131996 | 0.230368 | 0.199326 | 0.227405 | 0.229352 | 0.212721 |
| 123 | `fed_sample` | 0.151888 | 0.163915 | 0.247195 | 0.114242 | 0.169340 | 0.260930 | 0.210366 | 0.292131 | 0.215417 | 0.258211 |
| 123 | `fed_class_noise` | 0.152491 | 0.171002 | 0.231968 | 0.109977 | 0.170776 | 0.261956 | 0.217627 | 0.263052 | 0.216126 | 0.260289 |
| 2026 | `fed_sample` | 0.151118 | 0.095677 | 0.116395 | 0.125897 | 0.133929 | 0.278583 | 0.249350 | 0.229790 | 0.247053 | 0.241965 |
| 2026 | `fed_class_noise` | 0.151145 | 0.094828 | 0.114970 | 0.135125 | 0.133386 | 0.278583 | 0.226319 | 0.228081 | 0.255344 | 0.241521 |

## 8. Interpretation

1. **Realized non-IID structure:** Client class composition, JSD, entropy, and size imbalance vary by seed and α. No single α value is a substitute for measuring the realized partition.
2. **Performance:** Macro-F1 and Balanced Accuracy vary across seed–partition outcomes. There is no common monotone performance pattern over α across seeds and methods.
3. **Aggregation:** `fed_class_noise` has condition-dependent paired differences and no consistent advantage over `fed_sample`.
4. **Class behavior:** DDoS, DoS, Mirai, Web, and low-support Malware/BruteForce recall depend strongly on the realized condition. The fixed-9 summary can hide individual class failures, so confusion matrices and class metrics remain essential.
5. **Checkpoint budget:** Selected rounds varied (rounds 1–5); several arms selected a round before the maximum. Selection identifies the best observed validation checkpoint among the evaluated rounds, not the optimal training duration or whether additional rounds would help.
6. **Small clients:** The 64 cap is bounded by available local rows; no data duplication was introduced.
7. **Causal interpretation:** α changes the generated partition and therefore local sample sizes/supports as well as heterogeneity. The observed relationships are descriptive, not evidence that one mechanism alone caused the score movement.

## 9. Limitations and academic scope

- Rare-class quota sampling does not represent natural attack prevalence.
- Three seeds are repeated samples from one CICIoT2023 source pool, not independent datasets.
- Minority test supports are limited, particularly Malware (88) and BruteForce (100).
- This clean E3 revalidation is not an exact reproduction of the historical E3 pipeline.
- The fixed four-qubit fidelity kernel is simulated; no quantum advantage is demonstrated.
- The federation is a single-process software simulation. The communication count is not a physical network measurement. No real edge energy, latency, or process-isolation result is available.
- `fed_class_noise` is an aggregation weighting rule, not physical quantum noise. `locality` is not formal Differential Privacy or secure aggregation.
- No centralized Nyström SVC was run in E3; comparisons to E2’s central model are not part of this E3 matrix.

## 10. Sources

For each seed–alpha condition, primary artifacts are `run_manifest.json`, `results.json`, and each method’s `experiment_manifest.json`, `round_metrics.csv`, `test_metrics.json`, checkpoint file, and `raw_results.csv` under the result directory shown in Section 2. Data provenance is in `results/clean_data_validation/rare_class/seed_{seed}/manifest.json` and corresponding E1 clean artifacts. E2 IID values come from `E2_CLEAN_RARE_THREE_SEED_COMPARISON.md`. The Mirai correction was checked against the seed-42/α=0.1 pilot report and raw saved confusion matrix.

## 11. Conclusion

The 12-condition clean E3 matrix is complete and validated as a controlled software-simulation comparison across the tested seed-specific Dirichlet partitions. It documents substantial variation in realized client composition and class-level outcomes, with no consistent winner between the two aggregation rules. It does not prove a general causal effect of α, robust performance across arbitrary Non-IID populations, aggregation superiority, quantum advantage, or physical-system scalability. The evidence supports a bounded descriptive account of this dataset and protocol, with the low class-level utility and single-source-pool replication limits stated explicitly. No E4–E9 experiment was started.
