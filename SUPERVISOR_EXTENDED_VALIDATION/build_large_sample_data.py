"""Build only the predeclared five-seed 10k/25k/50k nested extension."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import SUPERVISOR_REVISION.build_extended_clean_samples as builder

SEEDS = (42, 123, 2026, 31415, 27182)
SIZES = (600, 1200, 2400, 4800, 10000, 25000, 50000)
OUT = ROOT / "results/supervisor_extended_validation/large_sample_data_attempt01"
SMALL = ROOT / "results/supervisor_extended_validation/data_attempt02"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite large-data attempt: {OUT}")
    source_db = ROOT / "results/supervisor_extended_validation/data_attempt01/source_identity_scan.sqlite"
    OUT.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source_db, OUT / "source_identity_scan.sqlite")
    builder.SEEDS = SEEDS
    builder.SIZES = SIZES
    builder.OUT = OUT
    builder.main()
    manifest_path = OUT / "data_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_config = json.loads((ROOT / "SUPERVISOR_EXTENDED_VALIDATION/experiment_config.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETED" or tuple(manifest.get("seeds", ())) != SEEDS:
        raise RuntimeError("Large-sample clean data build did not complete")
    # Exact old-size training identity parity is mandatory for all five seeds.
    for seed in SEEDS:
        previous = None
        holdouts = None
        for size in SIZES:
            path = OUT / f"seed{seed}_train{size}.npz"
            with np.load(path, allow_pickle=False) as z:
                ids = {name: set(z[f"feature_ids_{name}"].astype(str).tolist()) for name in ("train", "validation", "test")}
            if any(ids[a] & ids[b] for a,b in (("train","validation"),("train","test"),("validation","test"))):
                raise RuntimeError(f"Feature-identity leakage at seed={seed}, n={size}")
            current = (ids["validation"], ids["test"])
            if holdouts is None:
                holdouts = current
            elif current != holdouts:
                raise RuntimeError(f"Holdouts differ across sample sizes for seed={seed}")
            if previous is not None and not previous.issubset(ids["train"]):
                raise RuntimeError(f"Nested train identity check failed for seed={seed}, n={size}")
            previous = ids["train"]
            if size <= 4800:
                with np.load(SMALL / f"seed{seed}_train{size}.npz", allow_pickle=False) as old:
                    old_ids = set(old["feature_ids_train"].astype(str).tolist())
                if old_ids != ids["train"]:
                    raise RuntimeError(f"Existing five-seed identities changed for {seed}/{size}")
    manifest["source_scan_manifest_sha256"] = sha(ROOT / "results/supervisor_extended_validation/data_attempt02/data_manifest.json")
    manifest["config_sha256"] = sha(ROOT / "SUPERVISOR_EXTENDED_VALIDATION/experiment_config.json")
    manifest["five_seed_old_size_identity_parity"] = "PASS"
    manifest["nested_and_split_identity_validation"] = "PASS"
    manifest["large_sample_seeds"] = list(SEEDS)
    manifest["model_training_started"] = False
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status":"COMPLETED","seeds":len(SEEDS),"sizes":list(SIZES),
                      "large_cells":len(SEEDS)*3,"old_size_identity_parity":"PASS",
                      "manifest_sha256":sha(manifest_path),"output":OUT.relative_to(ROOT).as_posix()}))


if __name__ == "__main__":
    main()
