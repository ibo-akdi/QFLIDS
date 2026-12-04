"""Preprocessing-only evidence collection; never invokes a model or kernel."""
import hashlib
import importlib.metadata
import json
import pickle
import pickletools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.clean_data_protocol import load_clean_split
from src.config import load_config
from src.data_pipeline import GlobalPreprocessor

OUT = Path(__file__).resolve().parent
E1 = ROOT / 'results/clean_revalidation/e1_rare_seed42'
FAILED = ROOT / 'results/clean_revalidation/e2_rare_seed42'
DATA = ROOT / 'results/clean_data_validation/rare_class/seed_42'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def protected():
    paths = list(E1.rglob('*')) + list(FAILED.rglob('*')) + list(DATA.rglob('*'))
    paths += [ROOT / 'configs/e2_clean_rare_seed42_reference.yaml', ROOT / 'configs/academic_rare_class_clean.yaml']
    return {p.relative_to(ROOT).as_posix(): {'sha256': sha(p), 'bytes': p.stat().st_size,
            'mtime_ns': p.stat().st_mtime_ns} for p in sorted(paths) if p.is_file()}

def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')

def numeric(a, b):
    a, b = np.asarray(a), np.asarray(b)
    same_shape = a.shape == b.shape
    return {'shape_a': list(a.shape), 'shape_b': list(b.shape),
            'dtype_a': str(a.dtype), 'dtype_b': str(b.dtype), 'shape_equal': same_shape,
            'finite_a': bool(np.isfinite(a).all()), 'finite_b': bool(np.isfinite(b).all()),
            'max_absolute_difference': float(np.max(np.abs(a-b))) if same_shape and a.size else 0.,
            'mean_absolute_difference': float(np.mean(np.abs(a-b))) if same_shape and a.size else 0.,
            'array_equal': bool(np.array_equal(a,b)),
            'bit_equal': bool(same_shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()),
            'allclose_atol_1e-14_rtol_0': bool(same_shape and np.allclose(a,b,atol=1e-14,rtol=0)),
            'allclose_atol_1e-15_rtol_0': bool(same_shape and np.allclose(a,b,atol=1e-15,rtol=0))}

def state(a,b):
    records = {}
    def visit(x,y,p):
        if isinstance(x,np.ndarray) or isinstance(y,np.ndarray):
            records[p] = numeric(x,y)
        elif hasattr(x,'__dict__') and hasattr(y,'__dict__'):
            visit(vars(x),vars(y),p)
        elif isinstance(x,dict) and isinstance(y,dict):
            for key in sorted(set(x)|set(y)):
                visit(x.get(key),y.get(key),f'{p}.{key}')
        else:
            equal = bool(x == y)
            records[p] = {'a': repr(x), 'b': repr(y), 'equal': equal}
    visit(a,b,'preprocessor')
    return records

def protocol(path):
    ops = pickletools.genops(path.read_bytes())
    op,arg,_ = next(ops)
    return {'first_opcode': op.name, 'protocol': arg if op.name == 'PROTO' else 0}

def main():
    stage = sys.argv[1]
    if stage == 'baseline':
        if (OUT/'protected_before.json').exists():
            raise RuntimeError('Preservation baseline already exists')
        save('protected_before.json',protected())
    baseline = json.loads((OUT/'protected_before.json').read_text(encoding='utf-8'))
    a_path = E1/'data/preprocessor.pkl'
    b_path = FAILED/'data/preprocessor.pkl'
    with a_path.open('rb') as f: a=pickle.load(f)
    with b_path.open('rb') as f: b=pickle.load(f)
    loaded = {s:load_clean_split(DATA/f'{s}.npz') for s in ('train','validation','test')}
    e1m=json.loads((E1/'run_manifest.json').read_text(encoding='utf-8'))
    oldm=json.loads((FAILED/'run_manifest.json').read_text(encoding='utf-8'))
    report={'stage':stage, 'hash_e1':sha(a_path),'hash_failed':sha(b_path),
            'serialization':{'e1':protocol(a_path),'failed':protocol(b_path),'pickle_default':pickle.DEFAULT_PROTOCOL},
            'dependencies': {'e1':e1m['dependencies'],'failed':oldm['dependencies'],
                'current':{p:importlib.metadata.version(p) for p in ['numpy','scikit-learn','pandas','PyYAML','pennylane']}},
            'python':{'e1':e1m['python'],'failed':oldm['python'],'current':sys.version},
            'feature_names':loaded['train'][3],
            'feature_order_equal_all_splits':all(v[3]==loaded['train'][3] for v in loaded.values()),
            'input_artifact_hashes':{s:sha(DATA/f'{s}.npz') for s in loaded},
            'input_hashes_equal_e1':{s:sha(DATA/f'{s}.npz') == e1m['artifact_sha256'][s] for s in loaded},
            'old_state_comparison':state(a,b),
            'old_transforms':{s:numeric(a.transform(v[0]),b.transform(v[0])) for s,v in loaded.items()}}
    if stage == 'fixed':
        cfg=load_config(str(ROOT/'configs/e2_clean_rare_seed42_reference_v2.yaml'))
        fresh=GlobalPreprocessor(n_components=cfg.data.n_pca_components,
            angle_min=cfg.data.angle_range_min,angle_max=cfg.data.angle_range_max,
            random_state=cfg.data.pca_random_state)
        fresh.fit(loaded['train'][0])
        path=OUT/'refitted_v2_preprocessor.pkl'
        fresh.save(str(path))
        report.update({'new_hash':sha(path),'new_hash_matches_e1':sha(path)==e1m['preprocessing_artifact_sha256'],
            'new_state_comparison':state(a,fresh),
            'new_transforms':{s:numeric(a.transform(v[0]),fresh.transform(v[0])) for s,v in loaded.items()},
            'new_serialization':protocol(path)})
    report['protected_files_unchanged']=protected()==baseline
    report['protected_file_count']=len(baseline)
    save(f'{stage}_comparison.json',report)
    differing=[k for k,v in report['old_state_comparison'].items() if not v.get('equal',v.get('bit_equal',False))]
    print(json.dumps({k:v for k,v in report.items() if k in ['old_transforms','new_transforms','new_hash','new_hash_matches_e1','protected_files_unchanged','protected_file_count']},indent=2))
    print('OLD DIFFERING FIELDS:', differing)

if __name__=='__main__': main()
