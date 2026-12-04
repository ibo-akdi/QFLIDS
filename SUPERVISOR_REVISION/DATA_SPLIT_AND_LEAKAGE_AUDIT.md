# Data split and leakage audit

## Scope and method

Read-only audit of the source CSV content-identity audit and current clean E1 artifacts. The source audit compares exact 46-feature rows and labels; the clean loader independently validates exact row identities in the generated train/validation/test NPZs. No model was fit and no artifact was modified by the audit.

## Source CSV findings

The archived source audit records 5,491,971 train, 1,176,851 validation, and 1,176,851 test rows, with the same ordered 46-feature schema and zero conflicting labels for exact matching feature vectors. It found exact unique feature-vector matches across source splits: train–validation 57,744; train–test 57,847; validation–test 12,422. Within-source exact duplicate excess counts were 134,565 train, 6,297 validation, and 6,384 test rows. These are content matches, not proven repeated physical traffic events: persistent event IDs are unavailable. Accordingly, the original source files alone do not establish independent event-level partitions.

## Current clean artifacts

The clean protocol groups rows by canonical feature identity, rejects conflicting labels, assigns cross-split duplicate groups by fixed priority `test > validation > train`, then samples without replacement. Fresh `validate_clean_artifacts` checks on current artifacts yielded 600/1,000/5,000 rows and zero exact-content overlap for every pair of splits in Rare-Class seeds 42, 123, and 2026, and Natural-Prior seed 42. The audit output is in `results/supervisor_revision/clean_artifact_validation.json`; artifact hashes and manifest identities are recorded there.

This supports the limited claim of exact feature-content disjointness for the *current clean sampled artifacts*. It does not prove session, device, time-window, or attack-campaign independence. Source-level copies are removed from clean ownership before sampling; the resulting clean holdouts are still derived from the same CICIoT2023 source collection.

## Interpretation

- Current clean train/validation/test: exact canonical content overlap = 0 under the project's feature identity.
- Source CSV files: substantial duplicate/exact-content matches existed before clean canonicalization.
- Event-level independence: NOT IDENTIFIABLE from available fields.
- Same-source-pool generalization: remains a limitation; three seeds do not represent independent datasets.
- Clean artifacts were read-only during validation and remain unchanged.
