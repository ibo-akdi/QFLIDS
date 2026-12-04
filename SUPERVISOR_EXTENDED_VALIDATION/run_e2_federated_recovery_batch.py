"""Serial, fail-closed E2 recovery in a fresh attempt02 output root."""
from __future__ import annotations
import ast, csv, hashlib, json, math, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (31, 37, 43, 47, 53, 59, 61, 67, 71, 73)
ARMS = ("fed_sample", "fed_class_noise")
RUN_ROOT = ROOT / "results/supervisor_extended_validation/e2_federated_attempt02"
BATCH = ROOT / "results/supervisor_extended_validation/e2_federated_batch_attempt02"
DRIVER = ROOT / "SUPERVISOR_EXTENDED_VALIDATION/run_e2_extended_federated.py"

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-10)

def validate(seed):
    out = RUN_ROOT / f"seed{seed}_attempt02"
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    result_path = out / "results.json"
    doc = json.loads(result_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETED" or manifest.get("legacy_cache_used") is not False:
        raise RuntimeError("Incomplete run manifest or legacy cache use")
    if sha(result_path) != manifest.get("results_sha256"):
        raise RuntimeError("Results SHA-256 mismatch")
    if set(doc.get("aggregation_results", {})) != set(ARMS):
        raise RuntimeError("Unexpected E2 aggregation arms")
    provenance = doc.get("shared_provenance", {})
    partition = provenance.get("partition", [])
    if partition and sum(x["n_samples"] for x in partition) != 600:
        raise RuntimeError("Partition does not cover all 600 train rows")
    arm_shared = []
    for arm in ARMS:
        d = doc["aggregation_results"][arm]
        if len(d.get("round_metrics", [])) != 5 or not d.get("selected_state_matches_final_test_state"):
            raise RuntimeError(f"Round/checkpoint state validation failed for {arm}")
        if d.get("selected_model_state_hash") != d.get("final_test_model_state_hash"):
            raise RuntimeError(f"Selected/test state mismatch for {arm}")
        cp = out / d["checkpoint_path"]
        if not cp.is_file() or sha(cp) != d.get("checkpoint_sha256"):
            raise RuntimeError(f"Checkpoint SHA mismatch for {arm}")
        metrics = d["test_metrics"]
        names = ("benign", "ddos", "dos", "mirai", "recon", "spoofing", "web", "bruteforce", "malware")
        recalls = [float(metrics[f"per_class_recall_{name}"]) for name in names]
        f1s = [float(metrics[f"per_class_f1_{name}"]) for name in names]
        supports = [int(metrics[f"per_class_support_{name}"]) for name in names]
        if sum(supports) != 5000 or not close(sum(recalls) / 9, metrics["balanced_accuracy"]) or not close(sum(f1s) / 9, metrics["macro_f1"]):
            raise RuntimeError(f"Fixed-nine metric check failed for {arm}")
        if d.get("validation_selected_round") not in range(1, 6):
            raise RuntimeError(f"Invalid selected round for {arm}")
        arm_dir = out / arm
        child = json.loads((arm_dir / "experiment_manifest.json").read_text(encoding="utf-8"))
        if child.get("completion_status") != "success" or child.get("resumed_from") is not None:
            raise RuntimeError(f"Child manifest not a fresh success for {arm}")
        rows = list(csv.DictReader((arm_dir / "round_metrics.csv").open(encoding="utf-8")))
        if len(rows) != 5:
            raise RuntimeError(f"Expected five round rows for {arm}")
        for row in rows:
            clients = ast.literal_eval(row["client_gradient_subsample_class_counts"])
            if len(clients) != 3 or any(int(client["n_gradient_samples"]) != 64 for client in clients):
                raise RuntimeError(f"Per-client gradient sample mismatch for {arm}")
        arm_shared.append((d.get("landmark_sha256"), d.get("nystrom_transform_sha256"),
                           d.get("dataset_fingerprint_sha256"), provenance.get("initial_state_hash"),
                           [x.get("partition_sha256") for x in partition]))
    if arm_shared[0] != arm_shared[1]:
        raise RuntimeError("Aggregation arms do not share common provenance")
    return {"seed": seed, "status": "COMPLETED", "results_sha256": sha(result_path),
            "selected_rounds": {a: doc["aggregation_results"][a]["validation_selected_round"] for a in ARMS},
            "macro_f1": {a: doc["aggregation_results"][a]["test_metrics"]["macro_f1"] for a in ARMS},
            "balanced_accuracy": {a: doc["aggregation_results"][a]["test_metrics"]["balanced_accuracy"] for a in ARMS},
            "checkpoint_sha256": {a: doc["aggregation_results"][a]["checkpoint_sha256"] for a in ARMS},
            "partition_sizes": [x.get("n_samples") for x in partition],
            "gradient_subsample_per_client_per_round": 64}

def main():
    if BATCH.exists():
        raise FileExistsError(f"Refusing existing recovery batch directory: {BATCH}")
    if any((RUN_ROOT / f"seed{s}_attempt02").exists() for s in SEEDS):
        raise FileExistsError("Refusing to overwrite any attempt02 seed output")
    BATCH.mkdir(parents=True, exist_ok=False)
    manifest_path = BATCH / "batch_manifest.json"
    manifest = {"status": "RUNNING", "attempt": "attempt02", "planned_seeds": list(SEEDS),
                "completed_seeds": [], "failed_seed": None, "not_run_seeds": []}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for i, seed in enumerate(SEEDS):
        for mode in ("dry-run", "execute"):
            log = BATCH / f"seed{seed}_{mode.replace('-', '_')}.log"
            started = time.perf_counter()
            with log.open("xb") as stream:
                proc = subprocess.run([sys.executable, str(DRIVER), "--seed", str(seed), f"--{mode}"],
                                      cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
            if proc.returncode:
                manifest["status"] = "FAILED"
                manifest["failed_seed"] = {"seed": seed, "stage": mode, "returncode": proc.returncode, "log": log.name}
                manifest["not_run_seeds"] = list(SEEDS[i + 1:])
                manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                return 2
            if mode == "execute":
                try:
                    row = validate(seed)
                    row["elapsed_seconds"] = time.perf_counter() - started
                except Exception as exc:
                    manifest["status"] = "FAILED"
                    manifest["failed_seed"] = {"seed": seed, "stage": "artifact_validation", "error": f"{type(exc).__name__}: {exc}", "log": log.name}
                    manifest["not_run_seeds"] = list(SEEDS[i + 1:])
                    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                    return 2
                manifest["completed_seeds"].append(row)
                manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                print(f"COMPLETED E2 seed={seed} attempt02", flush=True)
    manifest["status"] = "COMPLETED"
    manifest["finished_unix"] = time.time()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
