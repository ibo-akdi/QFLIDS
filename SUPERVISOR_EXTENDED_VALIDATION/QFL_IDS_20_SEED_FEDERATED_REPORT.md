# 20-seed E2 federated aggregation extension

## Status

All 20 seeds have paired `fed_sample` and `fed_class_noise` records: five previously completed seeds plus 15 new seeds (five in attempt01 and ten in isolated attempt02). Seed31's failed attempt01 archive is preserved and excluded; both arms were rerun from scratch in attempt02 using a round-versioned immutable checkpoint hook. The exact external cause of the original Windows PermissionError is unconfirmed; repeated replacement of a fixed selected-checkpoint filename is the evidenced risky path.

## Per-arm descriptive summaries

| Aggregation | Metric | n | Mean ± sample SD | Median | Min–max | 95% t CI |
|---|---|---:|---:|---:|---:|---|
| fed_sample | macro_f1 | 20 | 0.1552 ± 0.0447 | 0.1483 | 0.0949–0.2385 | [0.1343, 0.1761] |
| fed_sample | balanced_accuracy | 20 | 0.2531 ± 0.0223 | 0.2487 | 0.2069–0.2935 | [0.2427, 0.2635] |
| fed_sample | accuracy | 20 | 0.2680 ± 0.1920 | 0.1556 | 0.1094–0.5816 | [0.1782, 0.3579] |
| fed_class_noise | macro_f1 | 20 | 0.1532 ± 0.0450 | 0.1463 | 0.0945–0.2334 | [0.1321, 0.1742] |
| fed_class_noise | balanced_accuracy | 20 | 0.2523 ± 0.0220 | 0.2497 | 0.2058–0.2917 | [0.2420, 0.2626] |
| fed_class_noise | accuracy | 20 | 0.2670 ± 0.1925 | 0.1546 | 0.1096–0.5816 | [0.1769, 0.3571] |

## Per-seed metrics and paired comparison

| Seed | fed_sample Macro-F1 | fed_class_noise Macro-F1 | Paired Δ | fed_sample BA | fed_class_noise BA |
|---:|---:|---:|---:|---:|---:|
| 7 | 0.104393 | 0.104396 | +0.000003 | 0.266368 | 0.266368 |
| 11 | 0.209565 | 0.212132 | +0.002567 | 0.245497 | 0.247935 |
| 17 | 0.147509 | 0.146327 | -0.001181 | 0.275014 | 0.274053 |
| 23 | 0.115306 | 0.118017 | +0.002711 | 0.248543 | 0.250764 |
| 29 | 0.108339 | 0.106650 | -0.001689 | 0.206856 | 0.205758 |
| 31 | 0.139389 | 0.139555 | +0.000167 | 0.239531 | 0.239531 |
| 37 | 0.212094 | 0.207280 | -0.004814 | 0.292748 | 0.287806 |
| 42 | 0.094912 | 0.094484 | -0.000427 | 0.230625 | 0.230368 |
| 43 | 0.208028 | 0.207863 | -0.000165 | 0.248790 | 0.248608 |
| 47 | 0.226820 | 0.226573 | -0.000246 | 0.266256 | 0.265852 |
| 53 | 0.192730 | 0.193333 | +0.000603 | 0.239917 | 0.244958 |
| 59 | 0.139932 | 0.139933 | +0.000001 | 0.256257 | 0.256257 |
| 61 | 0.109173 | 0.109845 | +0.000671 | 0.240785 | 0.242047 |
| 67 | 0.156591 | 0.156591 | +0.000000 | 0.226457 | 0.226457 |
| 71 | 0.238480 | 0.233442 | -0.005038 | 0.267002 | 0.265198 |
| 73 | 0.103677 | 0.103816 | +0.000139 | 0.231226 | 0.231305 |
| 123 | 0.151888 | 0.152491 | +0.000602 | 0.260930 | 0.261956 |
| 2026 | 0.151118 | 0.151145 | +0.000027 | 0.278583 | 0.278583 |
| 27182 | 0.149058 | 0.146258 | -0.002800 | 0.293526 | 0.291727 |
| 31415 | 0.144602 | 0.113478 | -0.031124 | 0.247436 | 0.230366 |

Paired Δ Macro-F1 (noise − sample): mean -0.002000, sample SD 0.007126, median +0.000001, 95% t interval [-0.005335, +0.001335] (df=19). Descriptive interval over seed/sample replicates from one source pool.

The per-seed raw table is also supplied as `e2_federated_per_seed_results.csv`.

## Effective training budget

Each client has 64 gradient rows per local round and there are three clients, five rounds and three local epochs. The actual logged distinct subsample size is 64/client/round (192 client-row selections per round); local epochs reuse the round subset. Exact cross-round union of row IDs was not retained in public artifacts, so total unique rows touched cannot be stated exactly. The total source training partition remains 600 rows, sizes 204/200/196 in this protocol.

## Runtime and communication

| Aggregation | Metric | n with retained costs | Mean ± sample SD | Median | Min–max |
|---|---|---:|---:|---:|---:|
| fed_sample | runtime seconds | 15 | 27.7144 ± 3.5064 | 26.875 | 23.187–36.002 |
| fed_sample | serialized communication bytes | 15 | 101646.0000 ± 0.0000 | 101646.000 | 101646.000–101646.000 |
| fed_class_noise | runtime seconds | 15 | 27.2646 ± 4.2547 | 26.591 | 21.095–37.919 |
| fed_class_noise | serialized communication bytes | 15 | 101646.0000 ± 0.0000 | 101646.000 | 101646.000–101646.000 |

These are software runtime and serialized communication accounting, not physical network measurements. Prior five-seed summaries do not retain per-arm costs for every seed; this table reports only the 15 new extended runs whose artifacts retain those measurements and gives the actual n.

## Limitations

Same CICIoT2023 pool, one run per seed/arm, descriptive paired intervals, no independent-dataset inference. The original seed42 attempt has a documented selected-checkpoint persistence limitation; its recorded metric arithmetic is usable but checkpoint reproducibility is partial. The extension hook affects only new attempt02 persistence, not aggregation or model behavior.
