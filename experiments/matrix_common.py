"""Shared, frozen protocol helpers for the six-condition RAM-H1200 experiment."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import csv

ROOT=Path(os.environ['RAM_PROJECT_ROOT']).resolve()
EXPERIMENT=os.environ.get('RAM_EXPERIMENT_ID','five_seed_v1')
assert re.fullmatch(r'[A-Za-z0-9_-]+',EXPERIMENT)
RUNS=ROOT/'runs/step3_matrix'/EXPERIMENT
OUT=ROOT/'results/step3_matrix'/EXPERIMENT
METHODS=('uniform','edge','entropy')
BUDGETS=(64,256)
SEEDS=(17,29,42,73,101)
QA=os.environ.get('RAM_QA_BASE')==str(ROOT) and (ROOT/'.synthetic').is_file()
if not __debug__: raise RuntimeError('Do not disable validation with python -O')
if QA and not ROOT.name.startswith('ram-qa-'): raise ValueError('Expected temporary QA root')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_json(path,value):
    path=Path(path)
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,delete=False) as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');tmp=Path(f.name)
    os.replace(tmp,path)

def save_csv(path,rows):
    if not rows:raise ValueError('Empty table')
    path=Path(path)
    with tempfile.NamedTemporaryFile(mode='w',newline='',dir=path.parent,delete=False) as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);tmp=Path(f.name)
    os.replace(tmp,path)

def cpu_tree(value):
    import torch
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
    return value

def save_torch(path,value):
    import torch
    with tempfile.NamedTemporaryFile(dir=Path(path).parent,delete=False) as f:tmp=Path(f.name)
    torch.save(cpu_tree(value),tmp);os.replace(tmp,path)

def state_hash(state):
    h=hashlib.sha256()
    for name,t in sorted(state.items()):
        t=t.detach().cpu().contiguous()
        h.update(name.encode());h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode());h.update(t.numpy().tobytes())
    return h.hexdigest()

def protocol():
    p=json.loads((OUT/'protocol.json').read_text())
    for rel,digest in p['core_source_sha256'].items():assert sha(Path(__file__).resolve().parents[1]/rel)==digest,'Core source changed: '+rel
    assert sha(ROOT/'work/manifest.json')==p['manifest_sha256']
    assert p['seeds']==list(SEEDS) and p['synthetic']==QA
    return p

def name(method,budget,seed):return f'{method}_{budget}_s{seed}'

def preload(rows,method,budget):
    import torch
    import numpy as np
    from cache_tokens import get_tokens
    pairs=[get_tokens(r,method,budget,ROOT/'work') for r in rows]
    data=(torch.from_numpy(np.stack([a for a,g in pairs])),torch.from_numpy(np.stack([g for a,g in pairs])),
          torch.tensor([r['boxes'] for r in rows],dtype=torch.float32),torch.tensor([r['mask'] for r in rows],dtype=torch.bool))
    assert data[0].shape==(len(rows),budget,16,16) and data[1].shape==(len(rows),budget,3)
    assert torch.isfinite(data[0]).all() and (data[0]>=0).all() and (data[0]<=1).all()
    assert torch.isfinite(data[1]).all() and torch.isfinite(data[2]).all() and data[3].all()
    return data

def make_loader(data,batch=16,order=None):
    from torch.utils.data import DataLoader,TensorDataset,Subset
    dataset=TensorDataset(*data)
    if order is not None:dataset=Subset(dataset,[int(i) for i in order])
    return DataLoader(dataset,batch_size=batch,shuffle=False,num_workers=0,pin_memory=not QA)

def metrics(boxes,rows):
    from results import joint_targets,per_joint_scores,summary_row
    truth,mask=joint_targets(rows)
    r=summary_row('model',None,None,per_joint_scores(boxes,truth,mask),rows)
    return {k:float(r[k]) for k in ('mean_iou','center_error_diagonal','iou_ge_0_5')}
