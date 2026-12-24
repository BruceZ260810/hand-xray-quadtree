"""Finish inference-only controls from the already completed 15-epoch pilot."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--run-id',required=True)
args=p.parse_args();root=args.root.resolve();os.umask(0o077)
sys.path.insert(0,str(root/'ram_nibi'))
from train import JointModel,predict
from cache_tokens import get_tokens
from data_pipeline import JOINTS,load_canvas
from results import joint_targets,per_joint_scores,summary_row,template

run=root/'runs/step2_uniform256'/args.run_id;out=root/'results/step2_uniform256'/args.run_id
summary=json.loads((out/'summary.json').read_text());config=json.loads((run/'config.json').read_text())
assert summary['overfit']['gate_passed']
raw=(root/'work/manifest.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()==config['manifest_sha256']
assert hashlib.sha256((root/'ram_nibi/train.py').read_bytes()).hexdigest()==config['model_source_sha256']
assert config['joint_order']==list(JOINTS)
manifest=json.loads(raw);train_rows=manifest['train'];val_rows=manifest['val']
history=list(csv.DictReader((out/'pilot_history.csv').open()))
assert [int(r['epoch']) for r in history]==list(range(1,config['pilot_epochs']+1))
assert torch.cuda.is_available() and torch.cuda.device_count()==1
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','2')))
torch.set_float32_matmul_precision(config['float32_matmul_precision'])
torch.backends.cudnn.benchmark=False

def save_json(path,obj):
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,delete=False) as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');tmp=Path(f.name)
    os.replace(tmp,path)
def preload(rows):
    pair=[get_tokens(r,'uniform',256,root/'work') for r in rows]
    return (torch.from_numpy(np.stack([x for x,g in pair])),torch.from_numpy(np.stack([g for x,g in pair])),
            torch.tensor([r['boxes'] for r in rows],dtype=torch.float32),
            torch.tensor([r['mask'] for r in rows],dtype=torch.bool))
def loader(data):
    return DataLoader(TensorDataset(*data),batch_size=config['batch_size'],shuffle=False,num_workers=0,pin_memory=True)
def score(boxes,rows):
    truth,mask=joint_targets(rows);s=per_joint_scores(boxes,truth,mask)
    r=summary_row('uniform',256,config['seed'],s,rows)
    return {k:float(r[k]) for k in ('mean_iou','center_error_diagonal','iou_ge_0_5')}
@torch.inference_mode()
def evaluate(model,data,rows,normal=False):
    boxes,_=predict(model,loader(data),'cuda')
    assert boxes.shape==(len(rows),15,4) and np.isfinite(boxes).all()
    bad=int(np.count_nonzero(np.any(boxes[...,2:]<=0,axis=-1)))
    if normal:assert bad==0,'Degenerate normal-input predictions'
    return {**score(boxes,rows),'degenerate_boxes':bad},boxes

random.seed(config['seed']);np.random.seed(config['seed']);torch.manual_seed(config['seed']);torch.cuda.manual_seed_all(config['seed'])
data=preload(val_rows);model=JointModel().cuda()
initial,_=evaluate(model,data,val_rows,True)
state=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
assert state['config']==config
best_epoch=int(state['epoch']);model.load_state_dict(state['model']);del state
normal,normal_boxes=evaluate(model,data,val_rows,True)
saved_best=max(float(r['val_mean_iou']) for r in history)
assert abs(normal['mean_iou']-saved_best)<1e-5,'Saved best checkpoint differs from pilot history'
baseline=score(np.broadcast_to(template(train_rows),(len(val_rows),15,4)),val_rows)
print('BEST_CHECKPOINT_VERIFIED '+json.dumps(dict(epoch=best_epoch,**normal)),flush=True)

# Consecutive patient groups plus a cyclic shift by the largest group size.
# If max_group <= N/2 this guarantees every pair is cross-patient, without rejection sampling.
# When mathematically impossible, report the unavoidable same-patient count explicitly.
rng=np.random.default_rng(config['seed']+1000)
groups={}
for i,r in enumerate(val_rows):groups.setdefault(r['patient'],[]).append(i)
keys=sorted(groups);rng.shuffle(keys);ordered=[]
for key in keys:
    group=np.array(groups[key]);rng.shuffle(group);ordered.extend(group.tolist())
ordered=np.array(ordered,dtype=np.int64);largest=max(map(len,groups.values()));n=len(val_rows)
permutation=np.empty(n,dtype=np.int64);permutation[ordered]=np.roll(ordered,-largest)
assert sorted(permutation.tolist())==list(range(n)) and np.all(permutation!=np.arange(n))
cross=np.array([val_rows[i]['patient']!=val_rows[int(j)]['patient'] for i,j in enumerate(permutation)])
assert int(cross.sum())==min(n,2*(n-largest))
patch_permutation=rng.permutation(256)
save_json(run/'control_permutations.json',dict(image_permutation=permutation.tolist(),patch_permutation=patch_permutation.tolist()))
pairing=dict(method='patient-group cyclic shift',validation_hands=n,validation_patients=len(groups),
    largest_patient_group=largest,cross_patient_pairs=int(cross.sum()),same_patient_pairs=int((~cross).sum()),
    same_image_pairs=int(np.count_nonzero(permutation==np.arange(n))),source_marginal_distribution_preserved=True)
print('CONTROL_PAIRING '+json.dumps(pairing),flush=True)
variants={
    'shuffled_images':(data[0][permutation],data[1],data[2],data[3]),
    'constant_patches':(torch.full_like(data[0],.5),data[1],data[2],data[3]),
    'shuffled_patch_positions':(data[0][:,patch_permutation],data[1],data[2],data[3])}
controls={};predictions={}
for name,variant in variants.items():
    value,boxes=evaluate(model,variant,val_rows)
    value['mean_abs_box_change_vs_normal']=float(np.abs(boxes-normal_boxes).mean())
    value['iou_drop_vs_normal']=normal['mean_iou']-value['mean_iou']
    controls[name]=value;predictions[name]=boxes
    print('CONTROL '+name+' '+json.dumps(value),flush=True)

truth,mask=joint_targets(val_rows)
normal_iou=np.nanmean(per_joint_scores(normal_boxes,truth,mask)[...,0],axis=1)
swapped_iou=np.nanmean(per_joint_scores(predictions['shuffled_images'],truth,mask)[...,0],axis=1)
patient_keys=sorted(groups);lookup={key:i for i,key in enumerate(patient_keys)}
counts=np.zeros(len(patient_keys));totals=np.zeros(len(patient_keys))
for i,r in enumerate(val_rows):
    j=lookup[r['patient']];counts[j]+=1;totals[j]+=normal_iou[i]-swapped_iou[i]
draws=np.random.default_rng(2026).multinomial(len(patient_keys),np.full(len(patient_keys),1/len(patient_keys)),size=2000)
ci=np.quantile((draws@totals)/(draws@counts),[.025,.975]).tolist()

summary['validation_template']=baseline
summary['pilot']=dict(epochs=config['pilot_epochs'],best_epoch=best_epoch,initial_validation=initial,
    initial_validation_recomputed_from_frozen_seed=True,normal_validation=normal,controls=controls,
    beats_training_template=bool(normal['mean_iou']>baseline['mean_iou']),
    validation_iou_gain_over_template=normal['mean_iou']-baseline['mean_iou'],
    image_pairing_iou_drop_patient_bootstrap_95=ci,control_pairing=pairing,
    sensitivity_check=dict(image_pairing=bool(controls['shuffled_images']['iou_drop_vs_normal']>.01),
        spatial_patch_pairing=bool(controls['shuffled_patch_positions']['iou_drop_vs_normal']>.01)),
    test_images_evaluated=0)
summary['diagnostic_completion']=dict(job_id=os.environ.get('SLURM_JOB_ID'),
    training_repeated=False,reason='Replace failed random rejection sampler with deterministic patient-aware cyclic pairing',
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

# Private, de-identified example titles; never copy these medical images into chat outputs.
from PIL import Image,ImageDraw
def overlay(rows,boxes,path):
    picks=sorted(set((0,len(rows)//2,len(rows)-1)))
    image=Image.new('RGB',(512*len(picks),540),'white')
    for col,i in enumerate(picks):
        panel=Image.fromarray(load_canvas(rows[i])).convert('RGB');draw=ImageDraw.Draw(panel)
        for j in range(15):
            for b,color in ((rows[i]['boxes'][j],'#66ff88'),(boxes[i,j],'#ff5050')):
                cx,cy,w,h=np.asarray(b)*512
                draw.rectangle((cx-w/2,cy-h/2,cx+w/2,cy+h/2),outline=color,width=1)
            b=boxes[i,j]*512;draw.text((max(0,b[0]-b[2]/2),max(0,b[1]-b[3]/2-10)),JOINTS[j],fill='#ff9090')
        image.paste(panel,(512*col,28))
        ImageDraw.Draw(image).text((512*col+4,5),f'Example {col+1}: green GT / red prediction',fill='black')
    image.save(path)
overlay(val_rows,normal_boxes,out/'validation_predictions_private.png')
indices=json.loads((run/'overfit_train_indices.json').read_text());small_rows=[train_rows[i] for i in indices]
state=torch.load(run/'overfit.pt',map_location='cpu',weights_only=True);model.load_state_dict(state['model']);del state
small_data=preload(small_rows);_,small_boxes=evaluate(model,small_data,small_rows,True)
overlay(small_rows,small_boxes,out/'overfit_predictions_private.png')
summary['status']='STEP2_RUN_COMPLETED'
summary['training_scope']='Bounded step-two pilot only; no six-condition formal run and no test metrics'
save_json(out/'summary.json',summary)
print('STEP2_RUN_COMPLETED '+str(out/'summary.json'),flush=True)
