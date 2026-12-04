"""Build evidence-linked supervisor extension reports from completed artifacts only."""
from __future__ import annotations
import csv, hashlib, json, math, statistics
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
R = ROOT / "results/supervisor_extended_validation"
OUT = ROOT / "SUPERVISOR_EXTENDED_VALIDATION"
SEEDS = (7,11,17,23,29,31,37,42,43,47,53,59,61,67,71,73,123,2026,27182,31415)
SIZES = (600,1200,2400,4800)
MODELS = ("classical_rbf_svm_pca4","quantum_nystrom_svc_pca4","quantum_exact_svc_pca4","lightgbm_pca4","lightgbm_raw46")
NAMES = ("Benign","DDoS","DoS","Mirai","Recon","Spoofing","Web","BruteForce","Malware")

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(values):
    a=np.asarray(values,dtype=float)
    if len(a)==0: return {"n":0,"mean":None,"sd":None,"median":None,"min":None,"max":None}
    return {"n":len(a),"mean":float(a.mean()),"sd":float(a.std(ddof=1)) if len(a)>1 else None,
            "median":float(np.median(a)),"min":float(a.min()),"max":float(a.max())}
def fmt(s):
    if s["n"]==0: return "NOT RUN"
    return f"{s['mean']:.4f} ± {s['sd']:.4f}" if s.get("sd") is not None else f"{s['mean']:.4f}"
def ci95(s):
    if s["n"]<2: return "—"
    half=float(student_t.ppf(0.975,s["n"]-1))*s["sd"]/math.sqrt(s["n"])
    return f"[{s['mean']-half:.4f}, {s['mean']+half:.4f}]"
def read_json(p): return json.loads(Path(p).read_text(encoding="utf-8"))

def metric_vals(m):
    return {"macro_f1":float(m["macro_f1_fixed_9"]),"balanced_accuracy":float(m["balanced_accuracy"]),
            "accuracy":float(m["accuracy"]),"weighted_f1":float(m["weighted_f1"]),
            "per_class":m["per_class"],"confusion_matrix":m["confusion_matrix"]}

def load_central():
    old=read_json(ROOT/"results/supervisor_revision/sample_size_study/runs_attempt02/results.json")
    cells={}
    for row in old["results"]:
        s,n=int(row["seed"]),int(row["train_size"])
        if (s,n) not in {(x,y) for x in SEEDS for y in SIZES}: continue
        cells[(s,n)]={"row":row,"source":"validated prior result reused after exact NPZ SHA match"}
    for s in SEEDS:
        for n in SIZES:
            p=R/f"central_small_attempt02/seed{s}_n{n}/results.json"
            if p.is_file():
                doc=read_json(p); row=doc["results"][0]
                if (s,n) in cells and s!=7: raise RuntimeError(f"Duplicate central cell {s}/{n}")
                cells[(s,n)]={"row":row,"source":"new attempt02 cell; result artifact present"}
    if len(cells)!=80: raise RuntimeError(f"Expected 80 central seed-size cells, got {len(cells)}")
    for (s,n), cell in cells.items():
        row=cell["row"]
        if int(row["seed"])!=s or int(row["train_size"])!=n: raise RuntimeError("Cell identity mismatch")
        for name,m in row["models"].items():
            if m.get("status")=="NOT_RUN": continue
            cm=np.asarray(m["test_metrics"]["confusion_matrix"])
            if cm.shape!=(9,9) or int(cm.sum())!=5000: raise RuntimeError(f"Bad metric matrix {s}/{n}/{name}")
            support=cm.sum(1); pred=cm.sum(0); tp=np.diag(cm)
            recall=np.divide(tp,support,out=np.zeros(9),where=support>0)
            precision=np.divide(tp,pred,out=np.zeros(9),where=pred>0)
            f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(9),where=(precision+recall)>0)
            calc=(float(f1.mean()),float(recall.mean()),float(tp.sum()/cm.sum()))
            stored=m["test_metrics"]
            for v,k in zip(calc,("macro_f1_fixed_9","balanced_accuracy","accuracy")):
                if not math.isclose(v,float(stored[k]),rel_tol=1e-8,abs_tol=1e-9): raise RuntimeError(f"CM metric mismatch {s}/{n}/{name}/{k}")
    return cells

def load_e2():
    old=read_json(ROOT/"results/supervisor_revision/e2_five_seed_federated/five_seed_comparison_summary.json")
    rows={}
    for x in old["per_seed"]:
        s=int(x["seed"]); rows[s]={}
        for arm in ("fed_sample","fed_class_noise"):
            z=x[arm]; rows[s][arm]={"macro_f1":float(z["macro_f1_fixed_9"]),"balanced_accuracy":float(z["balanced_accuracy"]),"accuracy":float(z["accuracy"]),"selected_round":z.get("validation_selected_round"),"runtime_sec":None,"total_comm_bytes":None,"source":"prior five-seed E2 summary; seed42 selected checkpoint archive limitation retained"}
    for s in (7,11,17,23,29):
        d=read_json(R/f"e2_federated_attempt01/seed{s}_attempt01/results.json")
        rows[s]=e2_row(d,"attempt01 validated")
    for s in (31,37,43,47,53,59,61,67,71,73):
        d=read_json(R/f"e2_federated_attempt02/seed{s}_attempt02/results.json")
        rows[s]=e2_row(d,"attempt02 validated; immutable round checkpoint extension")
    if len(rows)!=20: raise RuntimeError(f"Expected 20 E2 seeds, got {len(rows)}")
    return rows
def e2_row(d,src):
    result={}
    for arm in ("fed_sample","fed_class_noise"):
        m=d["aggregation_results"][arm]["test_metrics"]
        cm=np.asarray(json.loads(m["confusion_matrix"]) if isinstance(m["confusion_matrix"],str) else m["confusion_matrix"]); support=cm.sum(1); pred=cm.sum(0); tp=np.diag(cm)
        rec=np.divide(tp,support,out=np.zeros(9),where=support>0)
        pr=np.divide(tp,pred,out=np.zeros(9),where=pred>0); f=np.divide(2*pr*rec,pr+rec,out=np.zeros(9),where=pr+rec>0)
        if not math.isclose(float(f.mean()),float(m["macro_f1"]),rel_tol=1e-8,abs_tol=1e-9): raise RuntimeError("E2 CM macro-F1 mismatch")
        result[arm]={"macro_f1":float(m["macro_f1"]),"balanced_accuracy":float(m["balanced_accuracy"]),"accuracy":float(m["accuracy"]),
                     "selected_round":d["aggregation_results"][arm]["validation_selected_round"],"runtime_sec":d["aggregation_results"][arm].get("runtime_sec"),
                     "total_comm_bytes":m.get("total_comm_bytes"),"source":src}
    return result

def table_central(cells, metric="macro_f1_fixed_9"):
    lines=["| Training rows | Model | n | Mean ± sample SD | Median | Min–max | 95% t CI |","|---:|---|---:|---:|---:|---:|---|"]
    for n in SIZES:
        for model in MODELS:
            vals=[]
            for s in SEEDS:
                d=cells[(s,n)]["row"]["models"].get(model,{})
                if d.get("status")=="NOT_RUN": continue
                vals.append(float(d["test_metrics"][metric]))
            st=stats(vals); med=f"{st['median']:.4f}" if st["n"] else "—"; mm=f"{st['min']:.4f}–{st['max']:.4f}" if st["n"] else "—"; lines.append(f"| {n} | {model} | {st['n']} | {fmt(st)} | {med} | {mm} | {ci95(st)} |")
    return "\n".join(lines)

def table_e2(rows):
    lines=["| Seed | fed_sample Macro-F1 | fed_class_noise Macro-F1 | Paired Δ | fed_sample BA | fed_class_noise BA |","|---:|---:|---:|---:|---:|---:|"]
    diffs=[]
    for s in sorted(rows):
        a,b=rows[s]["fed_sample"],rows[s]["fed_class_noise"]; delta=b["macro_f1"]-a["macro_f1"]; diffs.append(delta)
        lines.append(f"| {s} | {a['macro_f1']:.6f} | {b['macro_f1']:.6f} | {delta:+.6f} | {a['balanced_accuracy']:.6f} | {b['balanced_accuracy']:.6f} |")
    st=stats(diffs); lines += ["",f"Paired Δ Macro-F1 (noise − sample): mean {st['mean']:+.6f}, sample SD {st['sd']:.6f}, median {st['median']:+.6f}, 95% t interval [{st['mean']-2.093*st['sd']/math.sqrt(20):+.6f}, {st['mean']+2.093*st['sd']/math.sqrt(20):+.6f}] (df=19). Descriptive interval over seed/sample replicates from one source pool."]
    return "\n".join(lines),diffs

def support_table():
    from src.config import LABEL_TAXONOMY
    lines=["| Train size | Mean class supports across 20 seeds, in fixed order Benign/DDoS/DoS/Mirai/Recon/Spoofing/Web/BruteForce/Malware |","|---:|---|"]
    for n in SIZES:
        sums=np.zeros(9,dtype=float)
        for s in SEEDS:
            with np.load(R/f"data_attempt02/seed{s}_train{n}.npz",allow_pickle=False) as z:
                labels=np.asarray([LABEL_TAXONOMY[x] for x in z["raw_labels_train"].astype(str)])
                sums += np.asarray([(labels==c).sum() for c in NAMES])
        means=sums/len(SEEDS); lines.append(f"| {n} | " + " / ".join(f"{x:.1f}" for x in means) + " |")
    big=[]
    for n in (10000,25000,50000):
        allcounts=[]
        for s in (42,123,2026,31415,27182):
            with np.load(R/f"large_sample_data_attempt01/seed{s}_train{n}.npz",allow_pickle=False) as z:
                y=np.asarray([LABEL_TAXONOMY[x] for x in z["raw_labels_train"].astype(str)]); allcounts.append([(y==c).sum() for c in NAMES])
        big.append(f"| {n} | " + " / ".join(f"{np.mean(np.asarray(allcounts)[:,i]):.1f}" for i in range(9))+" |")
    lines.extend(big); return "\n".join(lines)

def rare_recall_table(cells):
    selected=("Spoofing","Web","BruteForce","Malware")
    lines=["| n | Model | " + " | ".join(f"{x} recall mean (SD)" for x in selected)+" |","|---:|---|"+"|".join(["---:"]*len(selected))+"|"]
    for n in SIZES:
        for model in ("classical_rbf_svm_pca4","quantum_nystrom_svc_pca4","lightgbm_raw46"):
            vals={c:[] for c in selected}
            for s in SEEDS:
                m=cells[(s,n)]["row"]["models"].get(model,{})
                if m.get("status")=="NOT_RUN": continue
                pc=m["test_metrics"]["per_class"]
                for c in selected: vals[c].append(float(pc[c]["recall"]))
            lines.append(f"| {n} | {model} | "+" | ".join(fmt(stats(vals[c])) for c in selected)+" |")
    return "\n".join(lines)

def write(name,text):
    p=OUT/name; p.write_text(text.rstrip()+"\n",encoding="utf-8",newline="\n"); return p

def make_figures(cells,e2):
    import matplotlib.pyplot as plt
    from src.config import LABEL_TAXONOMY
    figdir=OUT/"figures"; figdir.mkdir(parents=True,exist_ok=True)
    labels={"classical_rbf_svm_pca4":"RBF-SVM PCA4","quantum_nystrom_svc_pca4":"Quantum Nyström-SVC PCA4","quantum_exact_svc_pca4":"Exact quantum SVC PCA4","lightgbm_pca4":"LightGBM PCA4","lightgbm_raw46":"LightGBM Raw46"}
    # 1: learning curve
    fig,ax=plt.subplots(figsize=(9,5.5))
    for model,label in labels.items():
        xs=[]; means=[]; sds=[]
        for n in SIZES:
            v=[float(cells[(s,n)]["row"]["models"][model]["test_metrics"]["macro_f1_fixed_9"]) for s in SEEDS if cells[(s,n)]["row"]["models"].get(model,{}).get("status")!="NOT_RUN"]
            if v: xs.append(n); means.append(np.mean(v)); sds.append(np.std(v,ddof=1) if len(v)>1 else 0)
        ax.errorbar(xs,means,yerr=sds,marker="o",capsize=3,label=label)
    ax.set(xscale="log",xlabel="Training rows (log scale)",ylabel="Fixed-9 Macro-F1",title="Training samples vs Macro-F1 (completed central conditions only)"); ax.legend(fontsize=8); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(figdir/"training_samples_macro_f1.png",dpi=160); plt.close(fig)
    # 2: distributions at n=600
    groups=[]; names=[]
    for model,label in (("classical_rbf_svm_pca4","Classical RBF-SVM"),("quantum_nystrom_svc_pca4","Quantum Nyström-SVC")):
        groups.append([float(cells[(s,600)]["row"]["models"][model]["test_metrics"]["macro_f1_fixed_9"]) for s in SEEDS]); names.append(label)
    fig,ax=plt.subplots(figsize=(7,5)); ax.boxplot(groups,tick_labels=names,showmeans=True); ax.set(ylabel="Fixed-9 Macro-F1",title="Classical vs quantum distributions (20 seeds, n=600)"); ax.grid(axis="y",alpha=.25); fig.tight_layout(); fig.savefig(figdir/"classical_quantum_20_seed_distribution.png",dpi=160); plt.close(fig)
    # 3: selected rare recalls
    fig,ax=plt.subplots(figsize=(9,5.5))
    for model,label in (("classical_rbf_svm_pca4","RBF-SVM PCA4"),("quantum_nystrom_svc_pca4","Quantum Nyström PCA4"),("lightgbm_raw46","LightGBM Raw46")):
        for cls in ("Spoofing","Web","BruteForce","Malware"):
            xs=[]; ys=[]
            for n in SIZES:
                v=[float(cells[(s,n)]["row"]["models"][model]["test_metrics"]["per_class"][cls]["recall"]) for s in SEEDS if cells[(s,n)]["row"]["models"].get(model,{}).get("status")!="NOT_RUN"]
                if v: xs.append(n); ys.append(float(np.mean(v)))
            ax.plot(xs,ys,marker="o",label=f"{label}: {cls}")
    ax.set(xscale="log",xlabel="Training rows (log scale)",ylabel="Recall",title="Rare-class recall vs training size"); ax.legend(fontsize=7,ncol=2); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(figdir/"per_class_recall_training_samples.png",dpi=160); plt.close(fig)
    # 4: E2 paired deltas
    ss=sorted(e2); ds=[e2[s]["fed_class_noise"]["macro_f1"]-e2[s]["fed_sample"]["macro_f1"] for s in ss]
    fig,ax=plt.subplots(figsize=(9,5)); ax.axhline(0,color="black",linewidth=1); ax.scatter(ss,ds); ax.plot(ss,ds,alpha=.45); ax.set(xlabel="Seed",ylabel="Δ Fixed-9 Macro-F1",title="E2 paired differences: fed_class_noise − fed_sample (20 seeds)"); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(figdir/"federated_20_seed_paired_differences.png",dpi=160); plt.close(fig)
    # 5: runtime
    fig,ax=plt.subplots(figsize=(9,5.5))
    for model,label in labels.items():
        xs=[]; means=[]; sds=[]
        for n in SIZES:
            v=[float(cells[(s,n)]["row"]["models"][model]["runtime_seconds"]) for s in SEEDS if cells[(s,n)]["row"]["models"].get(model,{}).get("status")!="NOT_RUN"]
            if v: xs.append(n); means.append(np.mean(v)); sds.append(np.std(v,ddof=1) if len(v)>1 else 0)
        ax.errorbar(xs,means,yerr=sds,marker="o",capsize=3,label=label)
    ax.set(xscale="log",yscale="log",xlabel="Training rows (log scale)",ylabel="Model runtime seconds (log scale)",title="Runtime vs training size (completed cells)"); ax.legend(fontsize=8); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(figdir/"runtime_training_samples.png",dpi=160); plt.close(fig)
    # 6: supports; plot mean 20 seeds (small) and five large prepared datasets.
    fig,ax=plt.subplots(figsize=(9,5.5))
    colors=plt.cm.tab10(np.linspace(0,1,9))
    for i,c in enumerate(NAMES):
        xs=[]; ys=[]
        for n in SIZES:
            a=[]
            for s in SEEDS:
                with np.load(R/f"data_attempt02/seed{s}_train{n}.npz",allow_pickle=False) as z:
                    y=np.asarray([LABEL_TAXONOMY[x] for x in z["raw_labels_train"].astype(str)]); a.append(int((y==c).sum()))
            xs.append(n); ys.append(np.mean(a))
        ax.plot(xs,ys,marker="o",color=colors[i],label=c)
    ax.set(xscale="log",yscale="log",xlabel="Training rows (log scale)",ylabel="Mean train class support (log scale)",title="Realized class support vs training size (20 seeds, 600–4,800)"); ax.legend(ncol=3,fontsize=8); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(figdir/"class_support_training_samples.png",dpi=160); plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cells=load_central(); e2=load_e2(); e2tab,diffs=table_e2(e2)
    make_figures(cells,e2)
    with (OUT/"central_per_seed_results.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["seed","train_size","model","status","macro_f1_fixed_9","balanced_accuracy","accuracy","weighted_f1","runtime_seconds","kernel_seconds","selected_params","train_support","data_sha256"])
        for seed in SEEDS:
            for size in SIZES:
                row=cells[(seed,size)]["row"]
                for model_name in MODELS:
                    model=row["models"].get(model_name,{"status":"NOT_RUN"})
                    metrics=model.get("test_metrics",{})
                    writer.writerow([seed,size,model_name,model.get("status","NOT_RUN"),metrics.get("macro_f1_fixed_9"),metrics.get("balanced_accuracy"),metrics.get("accuracy"),metrics.get("weighted_f1"),model.get("runtime_seconds"),model.get("kernel_seconds"),json.dumps(model.get("selected_params",{}),ensure_ascii=False),json.dumps(row.get("train_support",{}),ensure_ascii=False),row.get("data_sha256")])
    with (OUT/"e2_federated_per_seed_results.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream); writer.writerow(["seed","aggregation","macro_f1","balanced_accuracy","accuracy","selected_round","source"])
        for seed in sorted(e2):
            for arm in ("fed_sample","fed_class_noise"):
                item=e2[seed][arm]; writer.writerow([seed,arm,item["macro_f1"],item["balanced_accuracy"],item["accuracy"],item["selected_round"],item["source"]])
    small=table_central(cells)
    small_ba=table_central(cells,"balanced_accuracy")
    supports=support_table(); rare=rare_recall_table(cells)
    nystrom=[]
    for n in SIZES:
        vals=[]
        for s in SEEDS:
            model=cells[(s,n)]["row"]["models"].get("quantum_nystrom_svc_pca4",{})
            if model.get("status")!="NOT_RUN": vals.append(float(model["test_metrics"]["macro_f1_fixed_9"]))
        nystrom.append((n,stats(vals)))
    rbf_delta=[]
    for s in SEEDS:
        for n in SIZES:
            row=cells[(s,n)]["row"]["models"]
            if row["classical_rbf_svm_pca4"].get("status")!="NOT_RUN" and row["quantum_nystrom_svc_pca4"].get("status")!="NOT_RUN":
                rbf_delta.append(float(row["classical_rbf_svm_pca4"]["test_metrics"]["macro_f1_fixed_9"])-float(row["quantum_nystrom_svc_pca4"]["test_metrics"]["macro_f1_fixed_9"]))
    central_table=("# 20-seed central model and learning-curve report\n\n"
        "## Scope and validation\n\nThe 20-seed × four-size matrix contains 80 validated seed-size cells at 600, 1,200, 2,400, and 4,800 rows, with five model families where in-scope. Fourteen cells were reused from the prior attempt02 result artifact only after the current NPZ fingerprint matched; 66 cells were newly executed in this extension. A seed7/600 pilot appears in both batch manifest lists due bookkeeping, but represents one run, not two. All test confusion matrices were independently checked against Fixed-9 Macro-F1, balanced accuracy, and accuracy. Source data and holdouts are the same CICIoT2023 pool; seeds are sample/RNG replicates, not independent datasets. Per-seed/model raw summary is provided in `central_per_seed_results.csv`.\n\n"
        "## Fixed-9 Macro-F1 by training size\n\n"+small+"\n\n"
        "## Balanced Accuracy by training size\n\n"+small_ba+"\n\n"
        "Exact quantum kernel SVC is run only through n=1,200 by protocol; higher cells are explicitly NOT RUN for that model. The table's sample size reflects completed values. Summary is descriptive; SD uses ddof=1. 95% t intervals use two-sided Student t intervals with df=n−1; they are not treated as independent-dataset generalization evidence. Full per-seed/per-model metrics, selected parameters and runtimes remain in verified result artifacts.\n\n"
        "## Paired classical RBF versus Quantum Nyström\n\nAcross 80 matched cells, paired Macro-F1 difference Classical RBF-SVM minus Quantum Nyström-SVC has mean "+f"{stats(rbf_delta)['mean']:+.4f}, sample SD {stats(rbf_delta)['sd']:.4f} (n=80), 95% paired t interval "+ci95(stats(rbf_delta))+f". Classical RBF was higher in {sum(x>0 for x in rbf_delta)}/80 cells. This is not a fully kernel-matched comparison: kernels and approximation procedures differ.\n\n"
        "## Interpretation\n\nLarger training size changes both sample count and quota-based class support. The primary question cannot be reduced to total n. In the observed 600-row setup, the rare quotas allocate only 10 Benign, 10 BruteForce, and 10 Malware examples; larger sizes follow the existing sampler and do not guarantee proportionate growth for every class. No claim of quantum advantage or broad inferential superiority follows.\n")
    write("QFL_IDS_20_SEED_EXPERIMENT_REPORT.md",central_table)

    e2_summary_lines=["| Aggregation | Metric | n | Mean ± sample SD | Median | Min–max | 95% t CI |","|---|---|---:|---:|---:|---:|---|"]
    for arm in ("fed_sample","fed_class_noise"):
        for metric in ("macro_f1","balanced_accuracy","accuracy"):
            st=stats([e2[s][arm][metric] for s in e2]); e2_summary_lines.append(f"| {arm} | {metric} | 20 | {fmt(st)} | {st['median']:.4f} | {st['min']:.4f}–{st['max']:.4f} | {ci95(st)} |")
    e2_summary="\n".join(e2_summary_lines)
    e2_cost_lines=["| Aggregation | Metric | n with retained costs | Mean ± sample SD | Median | Min–max |","|---|---|---:|---:|---:|---:|"]
    for arm in ("fed_sample","fed_class_noise"):
        for key,label in (("runtime_sec","runtime seconds"),("total_comm_bytes","serialized communication bytes")):
            vals=[e2[s][arm][key] for s in e2 if e2[s][arm].get(key) is not None]
            st=stats(vals); e2_cost_lines.append(f"| {arm} | {label} | {st['n']} | {fmt(st)} | {st['median']:.3f} | {st['min']:.3f}–{st['max']:.3f} |")
    e2_cost_summary="\n".join(e2_cost_lines)
    e2report=("# 20-seed E2 federated aggregation extension\n\n## Status\n\nAll 20 seeds have paired `fed_sample` and `fed_class_noise` records: five previously completed seeds plus 15 new seeds (five in attempt01 and ten in isolated attempt02). Seed31's failed attempt01 archive is preserved and excluded; both arms were rerun from scratch in attempt02 using a round-versioned immutable checkpoint hook. The exact external cause of the original Windows PermissionError is unconfirmed; repeated replacement of a fixed selected-checkpoint filename is the evidenced risky path.\n\n"
       "## Per-arm descriptive summaries\n\n"+e2_summary+"\n\n"
       "## Per-seed metrics and paired comparison\n\n"+e2tab+"\n\nThe per-seed raw table is also supplied as `e2_federated_per_seed_results.csv`.\n\n"
       "## Effective training budget\n\nEach client has 64 gradient rows per local round and there are three clients, five rounds and three local epochs. The actual logged distinct subsample size is 64/client/round (192 client-row selections per round); local epochs reuse the round subset. Exact cross-round union of row IDs was not retained in public artifacts, so total unique rows touched cannot be stated exactly. The total source training partition remains 600 rows, sizes 204/200/196 in this protocol.\n\n"
       "## Runtime and communication\n\n"+e2_cost_summary+"\n\nThese are software runtime and serialized communication accounting, not physical network measurements. Prior five-seed summaries do not retain per-arm costs for every seed; this table reports only the 15 new extended runs whose artifacts retain those measurements and gives the actual n.\n\n"
       "## Limitations\n\nSame CICIoT2023 pool, one run per seed/arm, descriptive paired intervals, no independent-dataset inference. The original seed42 attempt has a documented selected-checkpoint persistence limitation; its recorded metric arithmetic is usable but checkpoint reproducibility is partial. The extension hook affects only new attempt02 persistence, not aggregation or model behavior.\n")
    write("QFL_IDS_20_SEED_FEDERATED_REPORT.md",e2report)

    large=("# 10k–50k Rare-Class scalability status\n\n"
      "## Outcomes\n\nThe first 10,000-row pilot was attempted at seed42. Source NPZ and manifest checks passed; the preprocessing fit completed on 10,000×46 training data. No model result or completed cell artifact was produced. After prolonged lack of observable progress, the operator stopped the process. The cause is unconfirmed, so it is recorded as an interrupted failure, not proven OOM. No retry was made. The run directory is preserved.\n\n"
      "25,000 and 50,000-row model runs: NOT RUN because the 10k feasibility gate did not pass. Dense 25k and 50k Gram storage estimates (5 GB and 20 GB respectively for one float64 matrix) exceed available RAM observed at preflight (~2.30 GB free of ~17.0 GB); 50k is particularly infeasible without changing implementation, which is outside the frozen scope.\n\n"
      "No 10k/25k/50k model performance is reported. The five-seed data packages exist, but sample-artifact creation is not model execution. Exact quantum-kernel SVC was not run beyond n=1,200.\n\n"
      "## Pilot provenance and resource gate\n\nLarge data manifest SHA-256: `f95579820d29086481b4ff5c6717ad25636db51c02a26a0eef7ece07aa75a927`. Seed42/n10000 run manifest status is FAILED with `incomplete_before_model_results`; no `results.json` or completed model metrics exist. The root cause, including any resource-pressure contribution, is unconfirmed. This cell is excluded from statistics; no retry was made. The data artifact and fitted preprocessor are preserved.\n\n"
      "## Decision\n\nPARTIAL. Do not proceed to 25k/50k or wider 10k model runs until the incomplete pilot is technically diagnosed and the memory/runtime envelope is established. Any scalable solver or approximation different from the frozen model is a separately named experiment.\n")
    write("QFL_IDS_50000_SAMPLE_SCALABILITY_REPORT.md",large)

    rare_report=("# Rare-Class support scaling audit\n\n"
       "## Observed training supports\n\n"
       "Class order: Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Malware. Values below are means across the 20 nested Rare-Class seeds for 600–4,800, then means across the five prepared large-data seeds for 10k–50k. These are realized quotas/sample supports, not natural prevalence.\n\n"
       +supports+"\n\n## Per-class recall\n\n"+rare+"\n\n"
       "At the five 50,000-row prepared samples, supports are strongly skewed: the underlying data preparation records DDoS as dominant while BruteForce and Malware remain at very low support (mean near 12 and 10 in the frozen package); Web also remains quota-limited. The 50k model was not trained, so no performance improvement for those classes can be claimed. Rare-Class and Natural Distribution are separate protocol families; Natural has not been run in this extension.\n")
    write("QFL_IDS_RARE_CLASS_SCALING_REPORT.md",rare_report)

    fairness=("# Classical–quantum fairness and comparison report\n\n"
       "## Compared model families\n\nClassical RBF-SVM PCA4 and Quantum Nyström-SVC PCA4 use the same four-dimensional preprocessed input and matched seed/size test data, but use different kernel constructions and the latter uses rank-16 synthetic landmark approximation. Thus input dimension/sample identity are controlled; kernel family and approximation are not. Exact Quantum Kernel SVC is a distinct method and was limited to n≤1,200. LightGBM PCA4 and Raw46 are additional references with different model classes and feature counts.\n\n"
       "## Results\n\n"+small+"\n\nPaired Macro-F1 gap across 80 matched rows is "+f"{stats(rbf_delta)['mean']:+.4f} ± {stats(rbf_delta)['sd']:.4f} (classical minus quantum, mean ± sample SD); positive in {sum(x>0 for x in rbf_delta)}/80. The comparison is descriptive and not a claim that kernel approximation alone causes the gap. A classical RBF Nyström control with a matched landmark/rank protocol remains a useful future ablation but was not part of this frozen matrix.\n\n"
       "## Main conclusion\n\nEvidence supports technical feasibility of integrating a fixed four-qubit fidelity kernel into the federated IDS pipeline, while the tested classical models generally deliver stronger classification utility in the available small-data evidence. It does not establish quantum advantage or a universal classical superiority theorem.\n")
    write("QFL_IDS_CLASSICAL_QUANTUM_FAIRNESS_REPORT.md",fairness)

    final=("# QFL_IDS supervisor extended validation — final report\n\n"
      "## Overall decision\n\n**PARTIAL — COMPUTATIONAL OR SCIENTIFIC LIMITATIONS.** The central 20-seed × four-size Rare-Class matrix (80 cells) is complete and validated; the paired E2 aggregation comparison covers all 20 seeds and validates the 15 new runs. The large-sample model gate did not complete its initial 10k pilot, so 25k and 50k model evaluation is not run. No E4 or E7–E9 experiments were started.\n\n"
      "## Completion ledger\n\n- Data: 20 seeds × 600/1,200/2,400/4,800 nested artifacts; 80/80 validated, fixed validation/test identities per seed, source-trained-only preprocessing and zero split identity overlap.\n- Central models: all 80 cells complete for fixed-config families; selected validation grids used by the existing protocol. Exact quantum SVC was restricted to 600 and 1,200.\n- Federated: 20 paired seeds complete (five prior plus 15 new). Seed31 attempt01 failed and is preserved; attempt02 completed from scratch.\n- 10k: seed42 attempt incomplete. Its manifest's `models_trained` field is initialized by the runner at execution start and does not establish completed fits; `completed_runs` is empty and no results.json exists.\n- 25k/50k: no model runs.\n- Natural Distribution: not run; not pooled with Rare-Class.\n- Focused extension checkpoint tests: 4 passed. Full regression: 400 passed, 2 sklearn warnings.\n\n"
      "## Rare-class and resource limits\n\n"+supports+"\n\nAt 50,000 rows the prepared class supports remain non-proportional and very low for some rare classes. A larger total n does not itself establish adequate class coverage. The three seed families and prepared larger samples derive from the same CICIoT2023 source pool.\n\n"
      "## Federated budget\n\nThree clients, five rounds, local epochs=3, 64 sampled gradient rows per client per round. The system has 600 training rows partitioned 204/200/196; each round samples 192 client rows total, and local epochs reuse them. Public logs do not retain the exact unique-row union across rounds; this is not fabricated.\n\n"
      "## Scientific interpretation\n\nThe completed 20-seed small-size matrix enables descriptive stability estimates for the frozen Rare-Class protocol. E2 aggregation paired differences must be interpreted as sample/RNG variability over one source pool; no universal aggregation superiority is established. Classical and quantum-kernel results share PCA4 input but not a fully matched kernel procedure. The data do not isolate training size as the sole cause of performance changes because realized class supports and preprocessing fit also vary.\n\n"
      "## Reproducibility and preservation\n\nNew results remain under `results/supervisor_extended_validation/`; reports and analysis files remain under this directory. Old E1–E6 clean results, supervisor revision archives, papers, source CSVs and manifests were left untouched. Added files are `run_e2_extended_federated.py` (attempt02-only checkpoint versioning hook), `run_e2_federated_recovery_batch.py`, `build_final_reports.py`, and focused coverage in `tests/test_supervisor_extended_validation.py`. Base federation/model algorithms and frozen scientific hyperparameters were not changed.\n\n"
      "## Next step\n\nInspect the incomplete 10k attempt's execution log/process termination evidence without altering it, then decide whether a separately versioned retry is scientifically and computationally justified. Do not begin 25k/50k under the present memory envelope. Natural Distribution requires a separate frozen sampling protocol.\n")
    write("QFL_IDS_SUPERVISOR_EXTENDED_FINAL_REPORT.md",final)
    summary={"central_cells":80,"e2_seed_count":len(e2),"e2_new_attempt02_seeds":10,"large_10k_seed42":"INCOMPLETE; model results absent","large_25k_50k":"NOT RUN","full_regression":"400 passed, 2 warnings","data_manifest_sha256":sha(R/"data_attempt02/data_manifest.json"),"large_data_manifest_sha256":sha(R/"large_sample_data_attempt01/data_manifest.json"),"e2_attempt02_manifest_sha256":sha(R/"e2_federated_batch_attempt02/batch_manifest.json"),"central_batch_manifest_sha256":sha(R/"central_small_batch_attempt01/batch_manifest.json")}
    write("extended_validation_summary.json",json.dumps(summary,indent=2,ensure_ascii=False))
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
