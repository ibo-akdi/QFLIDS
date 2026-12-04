from pathlib import Path
import json,pandas as pd,numpy as np
root=Path('results/academic_e2_rare_class_seed42_20261019'); e2=root/'E2'
pre=json.load(open(root/'e2_preflight_manifest.json',encoding='utf8'))
e1m=json.load(open('results/academic_e1_rare_class_seed42_20261019/e1_manifest.json',encoding='utf8'))
if pre['split_raw_feature_label_sha256']!={'train':e1m['split_hashes']['train'],'val':e1m['split_hashes']['validation'],'test':e1m['split_hashes']['test']}:
 raise RuntimeError('E1 central comparator split mismatch')
labels=pre['class_names']
central=pd.read_csv('results/academic_e1_rare_class_seed42_20261019/E1/e1_raw_results.csv').query("model_name == 'QKSVM_Centralized_Clean'").iloc[0].to_dict()
q=json.load(open(e2/'federated/test_metrics.json',encoding='utf8'))
raw=pd.read_csv(e2/'classical_fedavg_metrics.csv').iloc[0].to_dict()
pca=pd.read_csv(e2/'classical_fedavg_pca4_metrics.csv').iloc[0].to_dict()
local=pd.read_csv(e2/'local_qksvm_metrics.csv')
rows=[]
def add(name,m,comm=0,total=None,paradigm=''):
 rows.append({'model':name,'accuracy':m.get('accuracy'),'balanced_accuracy':m.get('balanced_accuracy'),'macro_f1':m.get('macro_f1'),'macro_precision':m.get('macro_precision'),'macro_recall':m.get('macro_recall'),'fpr_macro_ovr':m.get('fpr'),'total_comm_bytes':comm,'train_time_sec':m.get('train_time_sec'),'inference_time_sec':m.get('inference_time_sec'),'kernel_time_sec':m.get('kernel_time_sec'),'total_time_sec':total if total is not None else m.get('total_time_sec'),'paradigm':paradigm})
add('Central-QKSVM (matched E1)',central,0,float(central['total_time_sec']),'centralized exact kernel; reused same-split E1 result')
add('Fed-QKSVM-Nystrom',q,int(q.get('total_comm_bytes',0)),float(q.get('total_time_sec',0)),'3-client, 2-round federated approximate kernel')
add('Classical-FedAvg-raw',raw,int(raw.get('total_comm_bytes',0)),float(raw.get('total_time_sec',0)),'3-client FedAvg logistic regression, 46 raw features')
add('Classical-FedAvg-PCA4',pca,int(pca.get('total_comm_bytes',0)),float(pca.get('total_time_sec',0)),'3-client FedAvg logistic regression, 4 PCA features')
for _,m in local.iterrows(): add(m['model_name'],m.to_dict(),0,float(m['total_time_sec']),'local-only QKSVM, evaluated on full held-out test split')
comparison=pd.DataFrame(rows); comparison.to_csv(e2/'comparison_central_local_federated.csv',index=False)
# detailed class metrics and confusion matrices from every requested model
class_rows=[]; cms={}
def put(model,rec):
 for c in labels:
  key=c.lower().replace(' ','_')
  class_rows.append({'model':model,'class':c,'precision':rec.get('per_class_precision_'+key),'recall':rec.get('per_class_recall_'+key),'f1':rec.get('per_class_f1_'+key),'support':rec.get('per_class_support_'+key)})
 cm=rec.get('confusion_matrix')
 if isinstance(cm,str):
  try: cm=json.loads(cm)
  except: cm=None
 cms[model]={'labels':labels,'matrix':cm}
put('Central-QKSVM',central); put('Fed-QKSVM-Nystrom',q)
put('Classical-FedAvg-raw',raw); put('Classical-FedAvg-PCA4',pca)
for _,m in local.iterrows(): put(m['model_name'],m.to_dict())
pd.DataFrame(class_rows).to_csv(e2/'all_models_per_class_metrics.csv',index=False)
(e2/'all_models_confusion_matrices.json').write_text(json.dumps(cms,indent=2,ensure_ascii=False),encoding='utf8')
# round outputs, keeping the difference between local-train client scores and global validation scores explicit
qround=pd.read_csv(e2/'federated/round_metrics.csv')
rawround=pd.read_csv(e2/'classical_fedavg_round_metrics.csv')
pcaround=pd.read_csv(e2/'classical_fedavg_pca4_round_metrics.csv')
# Build a plain markdown report (ASCII-safe output; detailed tables are in CSV/JSON).
lines=['# E2 rare-class pilot, seed 42','','Configuration: academic_rare_class.yaml; train/validation/test = 600/1,000/5,000. Only E2 ran. E3-E9 were not started. The rare-class protocol changes source/test class distribution relative to natural-prior E1.','', '## Central, local and federated comparison','','| Model | Accuracy | Balanced accuracy | Macro-F1 | Communication bytes | Model runtime (s) |','|---|---:|---:|---:|---:|---:|']
for _,r in comparison.iterrows(): lines.append(f"| {r['model']} | {r['accuracy']:.4f} | {r['balanced_accuracy']:.4f} | {r['macro_f1']:.4f} | {int(r['total_comm_bytes'])} | {r['total_time_sec']:.2f} |")
lines += ['', 'The centralized QKSVM reference is reused from rare E1 only after exact train/validation/test raw-feature+label hashes matched. Centralized QKSVM computes an exact global 600x600 train kernel and 5,000x600 test cross-kernel, then fits one precomputed-kernel SVC. Fed-QKSVM is algorithmically different: three clients form local Nyström feature maps with synthetic landmarks (rank 8), use client-local kernel subsamples of 8, run two local optimization rounds, and aggregate client updates. It is not an exact centralized SVC approximation under the same optimizer. Classical FedAvg is multinomial logistic regression with sample-weighted model averaging, once on 46 raw features and once on the same four PCA features.','',f"Fixed central QKSVM: accuracy {central['accuracy']:.4f}, BA {central['balanced_accuracy']:.4f}, Macro-F1 {central['macro_f1']:.4f}. Federated Nyström QKSVM: {q['accuracy']:.4f}, {q['balanced_accuracy']:.4f}, {q['macro_f1']:.4f}. Delta Fed minus central: accuracy {q['accuracy']-central['accuracy']:+.4f}, BA {q['balanced_accuracy']-central['balanced_accuracy']:+.4f}, Macro-F1 {q['macro_f1']-central['macro_f1']:+.4f}.",'','## Federated rounds and client scores','','Round-level client scores below are each client\'s training-shard Macro-F1 after the broadcast model; global validation Macro-F1 is computed from summed client-local validation confusion matrices. No validation or test rows/predictions were sent to the server.','', '| Model | Round | Global validation Macro-F1 | Client train Macro-F1 (C0,C1,C2) | Round seconds | Cumulative communication bytes |','|---|---:|---:|---|---:|---:|']
for _,r in qround.iterrows():
 clients=json.loads(r['client_f1s']) if isinstance(r.get('client_f1s'),str) else r.get('client_f1s',[])
 lines.append(f"| Fed-QKSVM-Nystrom | {int(r['round'])} | {r.get('global_val_macro_f1',np.nan):.4f} | {', '.join(f'{x:.4f}' for x in clients)} | {r['round_time_sec']:.2f} | {int(r['total_comm_bytes'])} |")
for model,frame in [('FedAvg raw',rawround),('FedAvg PCA4',pcaround)]:
 for _,r in frame.iterrows():
  clients=json.loads(r['client_macro_f1']) if isinstance(r.get('client_macro_f1'),str) else r.get('client_macro_f1',[])
  lines.append(f"| {model} | {int(r['round'])} | {r.get('global_val_macro_f1',np.nan):.4f} | {', '.join(f'{x:.4f}' for x in clients)} | N/A | N/A (see final cost) |")
lines += ['', 'Fed-QKSVM round time was approximately 7.90s in round 1 and 0.06s in round 2 (local Nyström features cached). Its total recorded communication was %d bytes (uplink %d, downlink %d), including client update/landmark traffic and aggregate evaluation reports. Raw-feature FedAvg total communication was %d bytes, of which %d were validation/test confusion-count report uploads; PCA4 FedAvg was %d bytes, also including %d report bytes. FedAvg costs include parameter updates/broadcasts and aggregate evaluation reports. Local-only QKSVM sends no communication. Central QKSVM sends no federated traffic.' % (int(q['total_comm_bytes']),int(q['upload_bytes']),int(q['download_bytes']),int(raw['total_comm_bytes']),int(raw.get('evaluation_report_upload_bytes',0)),int(pca['total_comm_bytes']),int(pca.get('evaluation_report_upload_bytes',0))), '', '## Client partition and per-class behavior','','All three training clients were generated from one deterministic IID-stratified index partition. Runtime equality checks passed for the quantum client arrays and the raw-feature client arrays; the E2 function independently repeated its exact index-equality assertion. Client train sizes are 204, 200, 196; their class counts are in clients/client_train_distribution.csv. Validation/test examples were deterministically sharded by class to clients and evaluated locally. Only aggregated confusion counts were recorded for global validation/test performance.','', '| Class | Fed-QKSVM Recall / F1 | Central QKSVM Recall / F1 | Raw FedAvg Recall / F1 |','|---|---:|---:|---:|']
for c in labels:
 def getpair(model):
  rec=next(x for x in class_rows if x['model']==model and x['class']==c)
  return f"{rec['recall']:.3f} / {rec['f1']:.3f}"
 lines.append(f"| {c} | {getpair('Fed-QKSVM-Nystrom')} | {getpair('Central-QKSVM')} | {getpair('Classical-FedAvg-raw')} |")
lines += ['', 'The rare-class train support differs substantially from natural E1: all nine labels are represented here, but BruteForce and Malware have only 10 training examples each. Test support is Malware 89 because that is the source maximum. Natural-prior E1 had zero training examples for Web, BruteForce and Malware; its test distribution also differed, so cross-run score changes are not a same-distribution causal comparison.','', '## Interpretation and limits','','Fed-QKSVM test Macro-F1 is substantially below centralized exact QKSVM and raw FedAvg in this pilot. The comparison is confounded by algorithmic factors: exact kernel SVC versus rank-8 Nyström map, client-local optimization and two-round update aggregation versus one global SVC solve, and the amount of kernel information. Raw FedAvg also has 46 features while QKSVM uses PCA4; PCA4 FedAvg is the feature-matched classical control. Thus the QKSVM-vs-raw-FedAvg difference cannot be attributed to federation alone. Even the QKSVM-vs-central difference combines federation, Nyström approximation and optimizer changes.','', 'Landmarks remained synthetic as configured; rank 8; local kernel subsample 8. All 3/3 clients participated in both rounds. PCA was fitted only on train. Central QKSVM metrics came from the matched seed-42 rare E1 split. Test was final evaluation only and was not used for tuning.','', 'One train-validation exact feature-vector collision was logged; feature equality does not establish reuse of the same raw record. There was no train-test collision.','', 'Artifacts: comparison_central_local_federated.csv; all_models_per_class_metrics.csv; all_models_confusion_matrices.json; federated/round_metrics.csv; classical_fedavg_round_metrics.csv; classical_fedavg_pca4_round_metrics.csv; client_train_distribution.csv; client_train_indices.json; e2_manifest.json.']
(e2/'e2_report.md').write_text('\n'.join(lines),encoding='utf8')
# finalized manifest
pre.update({'status':'success','central_reference':'rare E1 QKSVM; exact split hashes verified','outputs':['E2/e2_report.md','E2/comparison_central_local_federated.csv','E2/all_models_per_class_metrics.csv','E2/all_models_confusion_matrices.json','E2/federated/round_metrics.csv','E2/classical_fedavg_round_metrics.csv','E2/classical_fedavg_pca4_round_metrics.csv'],'E3_E9_started':False,'classical_fedavg_communication_includes_eval_reports':True})
(root/'e2_manifest.json').write_text(json.dumps(pre,indent=2,ensure_ascii=False),encoding='utf8')
print(comparison[['model','accuracy','balanced_accuracy','macro_f1','total_comm_bytes','total_time_sec']].to_string(index=False))
print('perclass rows',len(class_rows),'confusion models',len(cms)); print('report',e2/'e2_report.md')
