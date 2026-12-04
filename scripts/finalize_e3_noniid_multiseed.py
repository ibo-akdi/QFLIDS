"""Create E3 multi-seed tables from completed, immutable per-seed JSON outputs."""
import csv,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"/"e3_noniid_multiseed_seed42_123_2026_20261020"
SEEDS=(42,123,2026); ALPHAS=(0.1,0.5,1.0,10.0); MODELS=("Central-Nystrom-SVC-rank16","fed_sample","fed_class_noise")
def write(path,rows):
 fields=list(dict.fromkeys(k for row in rows for k in row))
 with path.open("w",newline="",encoding="utf-8") as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def main():
 records={}
 for s in SEEDS:
  records[s]={}
  for a in ALPHAS:
   p=OUT/f"seed_{s}"/f"alpha_{a:g}_metrics.json"
   if not p.exists(): raise FileNotFoundError(f"Incomplete seed result: {p}")
   records[s][a]=json.loads(p.read_text(encoding="utf-8"))
 per=[]
 for s in SEEDS:
  for a in ALPHAS:
   rec=records[s][a]
   for model in MODELS:
    if model.startswith("Central"):
     q=rec["methods"]["central_nystrom_rank16"]; train_time=q["fit_sec"]; comm=0; selected=None
    else:
     q=rec["methods"][model];train_time=q["training_wall_sec"];comm=q["communication_before_test"]["total_bytes"];selected=q["selected_round"]
    t=q["test"]
    per.append({"seed":s,"alpha":a,"model":model,"accuracy":t["accuracy"],"balanced_accuracy":t["balanced_accuracy"],"macro_f1":t["macro_f1"],"selected_round":selected,"communication_bytes_before_test_report":comm,"training_wall_sec":train_time})
 write(OUT/"per_seed_test_comparison.csv",per)
 aggregate=[]
 for a in ALPHAS:
  for model in MODELS:
   rs=[r for r in per if r["alpha"]==a and r["model"]==model]; out={"alpha":a,"model":model}
   for key in ("accuracy","balanced_accuracy","macro_f1","communication_bytes_before_test_report","training_wall_sec"):
    v=np.asarray([r[key] for r in rs],dtype=float);out[f"{key}_mean"]=float(v.mean());out[f"{key}_sd"]=float(v.std(ddof=1))
   aggregate.append(out)
 write(OUT/"alpha_mean_sd.csv",aggregate)
 classes=[]
 for a in ALPHAS:
  for model in MODELS:
   by_seed=[]
   for s in SEEDS:
    rec=records[s][a]
    q=rec["methods"]["central_nystrom_rank16"] if model.startswith("Central") else rec["methods"][model]
    by_seed.append(q["test"]["per_class"])
    for cname,sc in q["test"]["per_class"].items(): classes.append({"alpha":a,"model":model,"seed":s,"class":cname,**sc})
   for cname in by_seed[0]:
    for key in ("precision","recall","f1"):
     vals=[x[cname][key] for x in by_seed];classes.append({"alpha":a,"model":model,"seed":"mean_sd","class":cname,"support":by_seed[0][cname]["support"],f"{key}_mean":float(np.mean(vals)),f"{key}_sd":float(np.std(vals,ddof=1))})
 write(OUT/"class_metrics_per_seed_and_mean_sd.csv",classes)
 paired=[]
 for a in ALPHAS:
  for s in SEEDS:
   f=next(x for x in per if x["alpha"]==a and x["seed"]==s and x["model"]=="fed_sample");q=next(x for x in per if x["alpha"]==a and x["seed"]==s and x["model"]=="fed_class_noise")
   paired.append({"alpha":a,"seed":s,**{f"{k}_delta_quality_minus_fedavg":q[k]-f[k] for k in ("accuracy","balanced_accuracy","macro_f1")}})
 write(OUT/"paired_aggregation_differences.csv",paired)
 hetero=[]
 for s in SEEDS:
  pm=json.loads((OUT/f"seed_{s}"/"partition_manifest.json").read_text(encoding="utf-8"))
  for a in ALPHAS:
   p=pm[str(a)];h=p["heterogeneity"]
   hetero.append({"seed":s,"alpha":a,"client_sizes":";".join(str(c["n_samples"]) for c in p["client_stats"]),"class_diversity":";".join(str(c["class_diversity"]) for c in p["client_stats"]),"missing_classes_by_client":";".join("|".join(c["missing_classes"]) for c in p["client_stats"]),"weighted_entropy":h["mean_normalized_entropy_weighted"],"weighted_jsd":h["mean_client_jsd_weighted"],"missing_class_pairs":h["missing_client_class_pairs"],"client_size_cv":h["client_size_cv"],"forced_rebalance":json.dumps(h["forced_empty_client_rebalance"])})
 write(OUT/"heterogeneity_by_seed_alpha.csv",hetero)
 # Update completion manifest only after all aggregate artifacts are durable.
 p=OUT/"run_manifest.json"
 manifest=json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"experiment":"E3 Dirichlet non-IID multi-seed validation","seeds":SEEDS,"alphas":ALPHAS,"config":"configs/academic_rare_class.yaml","split_source":"verified archived E2 split files","rank":16,"kernel_subsample":64,"learning_rate":0.20,"local_epochs":3,"rounds":5,"checkpoint":"validation Macro-F1","test_policy":"evaluated after all checkpoints frozen"}
 manifest["aggregation_artifacts_completed"]=True;manifest["finalized_after_per_seed_runs"]=True;p.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
 print(f"Finalized aggregate reports in {OUT}")
if __name__=="__main__":main()
