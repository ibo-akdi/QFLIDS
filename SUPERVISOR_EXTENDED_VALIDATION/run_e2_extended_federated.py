"""Run one new seed under the already-audited frozen E2 five-seed driver."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from SUPERVISOR_REVISION import run_e2_five_seed_federated as e2

NEW_SEEDS = (7, 11, 17, 23, 29, 31, 37, 43, 47, 53, 59, 61, 67, 71, 73)


def install_immutable_checkpoint_hooks(federation_module, e2_runner_module):
    """Version each improving selected state, then materialize one immutable alias after selection.

    This is scoped to the supervisor extension. The preexisting E2 implementation and
    completed outputs are left untouched. The federation's atomic writer already
    supports the round placeholder and refuses to replace immutable round files.
    """
    original_persist = federation_module.persist_validation_checkpoint
    original_validate = e2_runner_module.validate_selected_checkpoint

    def persist_round_versioned(path, payload):
        target = Path(path)
        if target.name == "selected_validation_checkpoint.pkl":
            target = target.with_name("selected_validation_checkpoint_round_{round:02d}.pkl")
        return original_persist(str(target), payload)

    def validate_selected_alias(path, *, expected_round, **kwargs):
        path = Path(path)
        if path.name == "selected_validation_checkpoint.pkl" and not path.exists():
            versioned = path.with_name(f"selected_validation_checkpoint_round_{int(expected_round):02d}.pkl")
            if not versioned.is_file():
                raise FileNotFoundError(f"Immutable selected-round checkpoint missing: {versioned}")
            # Create the expected selected checkpoint once, after model selection.
            # Exclusive create prevents overwrite and fsync makes the alias durable.
            with versioned.open("rb") as source, path.open("xb") as target:
                shutil.copyfileobj(source, target)
                target.flush()
                os.fsync(target.fileno())
        return original_validate(path, expected_round=expected_round, **kwargs)

    federation_module.persist_validation_checkpoint = persist_round_versioned
    e2_runner_module.validate_selected_checkpoint = validate_selected_alias
    return original_persist, original_validate


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=NEW_SEEDS, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    # Reuse the audited E2 implementation without editing or changing its defaults.
    e2.SEEDS = NEW_SEEDS
    e2.DATA_DIR = Path("results/supervisor_extended_validation/data_attempt02")
    e2.OUTPUT_ROOT = Path("results/supervisor_extended_validation/e2_federated_attempt02")
    e2.OUTPUT_ATTEMPTS = {seed: f"seed{seed}_attempt02" for seed in NEW_SEEDS}
    if args.execute:
        from src import federation
        from src import clean_e2_runner
        install_immutable_checkpoint_hooks(federation, clean_e2_runner)
    return e2.main(["--seed", str(args.seed), "--dry-run" if args.dry_run else "--execute"])


if __name__ == "__main__":
    raise SystemExit(main())
