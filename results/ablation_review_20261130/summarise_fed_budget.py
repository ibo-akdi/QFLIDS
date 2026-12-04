"""Summarise the federated budget grids (validation-only selection per seed)."""
import glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

src = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
rows = [json.load(open(f)) for f in glob.glob(str(src / 'g_*.json'))]
d = pd.DataFrame(rows)
d['schedule'] = d['rounds'].astype(str) + 'x' + d['local_steps'].astype(str)
d['ws'] = np.where(d['subsample'] >= 1000, 'all_local_rows', '64_row_working_set')
d.drop(columns=['val_curve'], errors='ignore').to_csv(src / 'ablation_E_e2_grid.csv', index=False)
sel = []
for (seed, agg, ws), g in d.groupby(['seed', 'agg', 'ws']):
    g = g.sort_values(['best_validation_macro_f1', 'rounds'], ascending=[False, True])
    r = g.iloc[0]; sel.append(dict(seed=seed, agg=agg, ws=ws, schedule=r.schedule, lr=r.lr, reg=r.reg,
                                   val_f1=r.best_validation_macro_f1, round=r.best_validation_round,
                                   test_f1=r.test_macro_f1, test_ba=r.test_balanced_accuracy))
s = pd.DataFrame(sel); s.to_csv(src / 'ablation_E_e2_selected.csv', index=False)
print(s.round(4).to_string())
print(s.groupby(['agg', 'ws'])[['test_f1', 'test_ba']].agg(['mean', 'std']).round(4))

rows3 = [json.load(open(f)) for f in glob.glob(str(src / 'g3_*.json'))]
if rows3:
    d3 = pd.DataFrame(rows3); d3.to_csv(src / 'ablation_E_e3_grid.csv', index=False)
    sel3 = []
    for (seed, alpha, agg), g in d3.groupby(['seed', 'alpha', 'agg']):
        r = g.sort_values('best_validation_macro_f1', ascending=False).iloc[0]
        sel3.append(dict(seed=seed, alpha=alpha, agg=agg, lr=r.lr, reg=r.reg, round=r.best_validation_round,
                         val_f1=r.best_validation_macro_f1, test_f1=r.test_macro_f1, test_ba=r.test_balanced_accuracy))
    s3 = pd.DataFrame(sel3); s3.to_csv(src / 'ablation_E_e3_selected.csv', index=False)
    print(s3.groupby(['alpha', 'agg'])[['test_f1', 'test_ba']].agg(['mean', 'std']).round(4))
    rec = [json.load(open(f)) for f in glob.glob(str(src / 'r3_*.json'))]
    if rec:
        r3 = pd.DataFrame(rec); r3.to_csv(src / 'ablation_E_e3_recorded_budget.csv', index=False)
        print(r3.groupby(['alpha', 'agg'])[['test_macro_f1', 'test_balanced_accuracy']].agg(['mean', 'std']).round(4))
        # paired differences tuned - recorded
        m = s3.merge(r3[['seed', 'alpha', 'agg', 'test_macro_f1']], on=['seed', 'alpha', 'agg'])
        m['diff'] = m['test_f1'] - m['test_macro_f1']
        print('tuned - recorded:', m['diff'].describe().round(4).to_dict(), 'positive', int((m['diff'] > 0).sum()), '/', len(m))
        for agg, g in m.groupby('agg'): print(agg, 'mean diff', round(g['diff'].mean(), 4))
        pv = s3.pivot_table(index=['seed', 'alpha'], columns='agg', values='test_f1')
        dd = pv['fed_class_noise'] - pv['fed_sample']
        print('class_noise - sample (tuned):', round(dd.mean(), 4), round(dd.std(), 4), 'n', len(dd), 'pos', int((dd > 0).sum()))
