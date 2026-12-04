# Original 34-label to fixed 9-class mapping

Mapping follows `src/config.py::LABEL_TAXONOMY`. Counts below distinguish source-split prevalence from sampled clean-artifact support; Rare-Class and Natural-Prior protocols are not pooled.

- Raw labels: 34
- Canonical classes: Benign, BruteForce, DDoS, DoS, Malware, Mirai, Recon, Spoofing, Web
 - Source counts come from `source_csv_overlap.json`; clean counts come from each seed manifest.
- A zero in a clean sample means the label was not selected into that split, not absent from the original source data.

See `original_34_to_9_mapping.csv` for row-level source and clean support counts.
