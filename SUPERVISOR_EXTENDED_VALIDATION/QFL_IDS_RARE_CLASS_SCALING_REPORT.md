# Rare-Class support scaling audit

## Observed training supports

Class order: Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware. Values below are means across the 20 nested Rare-Class seeds for 600–4,800, then means across the five prepared large-data seeds for 10k–50k. These are realized quotas/sample supports, not natural prevalence.

| Train size | Mean class supports across 20 seeds, in fixed order Benign/DDoS/DoS/Mirai/Recon/Spoofing/Web/BruteForce/Malware |
|---:|---|
| 600 | 10.0 / 356.0 / 64.0 / 30.0 / 50.0 / 20.0 / 50.0 / 10.0 / 10.0 |
| 1200 | 18.0 / 821.0 / 184.0 / 37.0 / 50.0 / 20.0 / 50.0 / 10.0 / 10.0 |
| 2400 | 49.0 / 1696.0 / 400.0 / 115.0 / 50.0 / 20.0 / 50.0 / 10.0 / 10.0 |
| 4800 | 108.0 / 3458.0 / 818.0 / 256.0 / 50.0 / 40.0 / 50.0 / 10.0 / 10.0 |
| 10000 | 232.0 / 7255.0 / 1716.0 / 553.0 / 76.0 / 98.0 / 50.0 / 10.0 / 10.0 |
| 25000 | 588.0 / 18175.0 / 4317.0 / 1404.0 / 189.0 / 257.0 / 50.0 / 10.0 / 10.0 |
| 50000 | 1178.0 / 36385.0 / 8647.0 / 2817.0 / 380.0 / 521.0 / 50.0 / 12.0 / 10.0 |

## Per-class recall

| n | Model | Spoofing recall mean (SD) | Web recall mean (SD) | BruteForce recall mean (SD) | Malware recall mean (SD) |
|---:|---|---:|---:|---:|---:|
| 600 | classical_rbf_svm_pca4 | 0.1613 ± 0.0790 | 0.3598 ± 0.2361 | 0.2445 ± 0.1723 | 0.2483 ± 0.1888 |
| 600 | quantum_nystrom_svc_pca4 | 0.0958 ± 0.0663 | 0.3389 ± 0.2413 | 0.2695 ± 0.1695 | 0.2483 ± 0.1912 |
| 600 | lightgbm_raw46 | 0.5182 ± 0.0647 | 0.6880 ± 0.0589 | 0.3190 ± 0.1120 | 0.2710 ± 0.1140 |
| 1200 | classical_rbf_svm_pca4 | 0.1740 ± 0.0648 | 0.1685 ± 0.1033 | 0.1380 ± 0.0941 | 0.2040 ± 0.1103 |
| 1200 | quantum_nystrom_svc_pca4 | 0.1537 ± 0.0686 | 0.1088 ± 0.1123 | 0.1070 ± 0.0843 | 0.1545 ± 0.1067 |
| 1200 | lightgbm_raw46 | 0.4867 ± 0.0685 | 0.6773 ± 0.0525 | 0.3280 ± 0.1115 | 0.2534 ± 0.0944 |
| 2400 | classical_rbf_svm_pca4 | 0.1533 ± 0.0535 | 0.2505 ± 0.1133 | 0.1920 ± 0.1119 | 0.1938 ± 0.0968 |
| 2400 | quantum_nystrom_svc_pca4 | 0.1545 ± 0.0748 | 0.1702 ± 0.0986 | 0.1675 ± 0.1216 | 0.2097 ± 0.0780 |
| 2400 | lightgbm_raw46 | 0.4295 ± 0.0482 | 0.6296 ± 0.0556 | 0.2380 ± 0.1049 | 0.1705 ± 0.0793 |
| 4800 | classical_rbf_svm_pca4 | 0.1878 ± 0.0712 | 0.2567 ± 0.1155 | 0.2135 ± 0.1186 | 0.2023 ± 0.0857 |
| 4800 | quantum_nystrom_svc_pca4 | 0.1368 ± 0.0609 | 0.1374 ± 0.1237 | 0.1485 ± 0.0968 | 0.2210 ± 0.0960 |
| 4800 | lightgbm_raw46 | 0.5340 ± 0.0421 | 0.5911 ± 0.0590 | 0.1705 ± 0.0859 | 0.1136 ± 0.0676 |

At the five 50,000-row prepared samples, supports are strongly skewed: the underlying data preparation records DDoS as dominant while BruteForce and Malware remain at very low support (mean near 12 and 10 in the frozen package); Web also remains quota-limited. The 50k model was not trained, so no performance improvement for those classes can be claimed. Rare-Class and Natural Distribution are separate protocol families; Natural has not been run in this extension.
