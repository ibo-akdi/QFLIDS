# E2 selected-checkpoint reproducibility revalidation

## Finding in the completed archive

The original Seed 42 E2 Attempt02 remains a read-only historical result. It selected validation round 5, but its aggregation subdirectories retained round 2 and round 4 checkpoint artifacts only. The selected round-5 state artifact and selected/final model-state hashes were absent. The recorded confusion-matrix metrics still pass independent arithmetic checks; checkpoint reproducibility was therefore PARTIAL, not a metric failure.

## Isolated revalidation

A narrow `--supervisor-revalidation` option was added to the clean E2 runner. It is allowlisted only for seed 42 and exactly `results/supervisor_revision/e2_seed42_revalidation/`. Normal Seed 42 behavior remains read-only, and existing output paths remain fail-closed. For this isolated run only, `checkpoint_every=1` saves each of five round states; the existing validation-selection and checkpoint-persistence path is unchanged. No previous checkpoint was loaded and no E2 historical/clean result directory was written.

The isolated run completed with both `fed_sample` and `fed_class_noise`; each selected round 5. Each aggregation contains immutable `checkpoint_round_01.pkl` through `checkpoint_round_05.pkl`, plus the selected validation checkpoint. Run manifest records the selected round, checkpoint path, checkpoint SHA-256, selected state hash, final-test state hash, and equality flag. Observed selected checkpoint file SHA-256 values: `fed_sample` `6bdb1c0055d3d3d384a2969319567476422592f7cb4dd9c07489a8b7e0c79a58`; `fed_class_noise` `ec136dce97ecbff588523ea147055b12e5005ceb45035d37485e6fdf5c15156f`. Selected and final-test state fingerprints match per manifest for both arms.

The old result archive remains unchanged. This is a provenance revalidation, not a replacement of the originally published E2 attempt; its independently executed metrics are a separate result and must not be silently substituted into manuscript tables.


## Post-run state-chain and metric comparison

Independent post-run inspection of both `round_metrics.csv` files confirmed five transitions per aggregation and exact chained state prefixes: each round’s `hash_after` equals the next round’s `hash_before`; round 5 `hash_after` matches the selected-state prefix recorded in the root manifest. Immutable checkpoint files for rounds 1–5 exist in each arm. Validation Macro-F1/BA are recorded for every round; round 5 is the selected best Macro-F1 for both arms.

| Aggregation | Selected round | Round-5 validation Macro-F1 | Round-5 validation BA | Selected checkpoint SHA-256 | Selected/final state prefix | Old vs revalidation test metrics |
|---|---:|---:|---:|---|---|---|
| fed_sample | 5 | 0.087671 | 0.213139 | `6bdb1c0055d3d3d384a2969319567476422592f7cb4dd9c07489a8b7e0c79a58` | `dd08345ad1b2` / equal | Exact equality: Macro-F1 0.094912; BA 0.230625; accuracy 0.133400; weighted-F1 0.058357 |
| fed_class_noise | 5 | 0.092186 | 0.215917 | `ec136dce97ecbff588523ea147055b12e5005ceb45035d37485e6fdf5c15156f` | `38bea05e58c0` / equal | Exact equality: Macro-F1 0.094484; BA 0.230368; accuracy 0.133200; weighted-F1 0.058033 |

Thus the isolated revalidation reproduced the archived test metrics exactly while adding the previously missing selected-state persistence evidence. This does not retroactively add a round-5 checkpoint to the untouched historical archive.
