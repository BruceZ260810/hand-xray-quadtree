"""Bounded Uniform-256 diagnostics; train/validation only, never test evaluation."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

P = argparse.ArgumentParser()
P.add_argument('--root', type=Path, required=True)
P.add_argument('--run-id', required=True)
P.add_argument('--pilot-epochs', type=int, default=15)
P.add_argument('--overfit-steps', type=int, default=400)
args = P.parse_args()
root = args.root.resolve()
os.umask(0o077)
sys.path.insert(0, str(root/'ram_nibi'))
from train import JointModel, overlaps, train_epoch, predict
from cache_tokens import dataset_key, get_tokens
from data_pipeline import JOINTS, load_canvas
from results import joint_targets, per_joint_scores, summary_row, template

run = root/'runs/step2_uniform256'/args.run_id
run.mkdir(parents=True, exist_ok=False)
out = root/'results/step2_uniform256'/args.run_id
out.mkdir(parents=True, exist_ok=False)
SEED = 17
DEVICE = 'cuda'
assert torch.cuda.is_available() and torch.cuda.device_count()==1
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','2')))
torch.set_float32_matmul_precision('high')
torch.backends.cudnn.benchmark = False

def seed(value):
    random.seed(value); np.random.seed(value); torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)

def save_json(path, value):
    path=Path(path)
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,delete=False) as f:
        json.dump(value,f,indent=2,allow_nan=False); f.write('\n'); tmp=Path(f.name)
    os.replace(tmp,path)

def save_csv(path, rows):
    if not rows:return
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def checkpoint(path, model, **extra):
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    with tempfile.NamedTemporaryFile(dir=Path(path).parent,delete=False) as f:tmp=Path(f.name)
    torch.save({'model':state,'config':config,**extra},tmp)
    os.replace(tmp,path)

manifest_bytes=(root/'work/manifest.json').read_bytes()
manifest=json.loads(manifest_bytes)
mapping=json.loads((root/'work/audit.json').read_text())
assert mapping['joints']==list(JOINTS)
train_rows, val_rows=manifest['train'],manifest['val']
assert not ({r['patient'] for r in train_rows}&{r['patient'] for r in val_rows})
assert len(train_rows)==793 and len(val_rows)==140 and len(JOINTS)==15
cache_key=dataset_key(str(root/'work'))
config=dict(run_id=args.run_id,seed=SEED,method='uniform',budget=256,canvas=512,patch_pixels=16,
    architecture=dict(width=192,encoder_layers=12,heads=3,named_queries=15,pretrained=False),
    joint_order=list(JOINTS),loss=dict(l1_weight=5,giou_weight=2,normalization='mean over valid boxes and coordinates for L1'),
    optimizer=dict(name='AdamW',lr=0.0003,weight_decay=0.05,gradient_clip_norm=1.0),
    pilot_epochs=args.pilot_epochs,batch_size=16,overfit_hands=16,overfit_max_steps=args.overfit_steps,
    overfit_gate=dict(relative_loss_reduction=0.5,train_mean_iou=0.60),
    train_hands=len(train_rows),validation_hands=len(val_rows),test_images_evaluated=0,
    manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),cache_key=cache_key,
    model_source_sha256=hashlib.sha256((root/'ram_nibi/train.py').read_bytes()).hexdigest(),
    harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    source_revision=json.loads((root/'raw/source_revision.json').read_text())['revision'],
    float32_matmul_precision='high',torch=str(torch.__version__),cuda_build=torch.version.cuda,
    gpu=torch.cuda.get_device_name(0),gpu_memory_gib=torch.cuda.get_device_properties(0).total_memory/2**30,
    slurm_job_id=os.environ.get('SLURM_JOB_ID'),scope='step-two pilot, not six-condition formal comparison')
save_json(run/'config.json',config)
save_json(out/'config.json',config)
summary={'config':config,'status':'RUNNING','test_images_evaluated':0}
save_json(out/'summary.json',summary)
print('CONFIG_FROZEN '+json.dumps({k:config[k] for k in ('run_id','seed','budget','pilot_epochs','batch_size','train_hands','validation_hands','test_images_evaluated')}),flush=True)

def preload(rows):
    pairs=[get_tokens(r,'uniform',256,root/'work') for r in rows]
    patches=torch.from_numpy(np.stack([p for p,g in pairs]))
    geometry=torch.from_numpy(np.stack([g for p,g in pairs]))
    boxes=torch.tensor([r['boxes'] for r in rows],dtype=torch.float32)
    masks=torch.tensor([r['mask'] for r in rows],dtype=torch.bool)
    assert patches.shape==(len(rows),256,16,16) and geometry.shape==(len(rows),256,3)
    assert boxes.shape==(len(rows),15,4) and masks.all()
    assert torch.isfinite(patches).all() and torch.isfinite(geometry).all()
    assert torch.isfinite(boxes).all() and (boxes[...,2:]>0).all()
    assert torch.allclose(geometry[...,2],torch.full_like(geometry[...,2],1/16))
    return patches,geometry,boxes,masks

train_data=preload(train_rows); val_data=preload(val_rows)
print('TRAIN_VALIDATION_TENSORS_READY',flush=True)

def loader(data,batch=16,shuffle=False,epoch=0):
    return DataLoader(TensorDataset(*data),batch_size=batch,shuffle=shuffle,num_workers=0,
                      pin_memory=True,generator=torch.Generator().manual_seed(SEED+epoch))

def loss_fn(pred,target,mask):
    p,t=pred[mask],target[mask]
    _,giou=overlaps(p,t)
    l1=(p-t).abs().mean(); gl=(1-giou).mean()
    return 5*l1+2*gl,l1,gl

def metrics(boxes,rows):
    truth,mask=joint_targets(rows)
    scores=per_joint_scores(boxes,truth,mask)
    value=summary_row('uniform',256,SEED,scores,rows)
    return {k:float(value[k]) for k in ('mean_iou','center_error_diagonal','iou_ge_0_5')}

@torch.inference_mode()
def evaluate(model,data,rows):
    boxes,_=predict(model,loader(data),'cuda')
    assert boxes.shape==(len(rows),15,4) and np.isfinite(boxes).all()
    assert (boxes[...,2:]>0).all(), 'Degenerate predicted box'
    pred=torch.from_numpy(boxes)
    loss,l1,gl=loss_fn(pred,data[2],data[3])
    return {**metrics(boxes,rows),'loss':float(loss),'l1':float(l1),'one_minus_giou':float(gl)},boxes

# A known geometry identity, plus a masked NaN target, guards loss semantics.
b=torch.tensor([[[.3,.4,.2,.1],[.7,.7,.1,.1]]],device='cuda')
mask=torch.tensor([[True,False]],device='cuda')
t=b.clone(); t[:,1]=float('nan')
identity_loss,_,_=loss_fn(b,t,mask)
assert abs(float(identity_loss))<1e-5
iou,giou=overlaps(b[:,:1],b[:,:1]); assert torch.allclose(iou,torch.ones_like(iou)) and torch.allclose(giou,torch.ones_like(giou))
del b,t,mask,identity_loss,iou,giou

diagnostics=[]
for batch in (8,16):
    seed(SEED); model=JointModel().cuda().train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.05)
    x=train_data[0][:batch].cuda().requires_grad_(True)
    geometry=train_data[1][:batch].cuda(); target=train_data[2][:batch].cuda(); mask=train_data[3][:batch].cuda()
    torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
    pred=model(x,geometry)
    assert pred.shape==(batch,15,4) and torch.isfinite(pred).all() and (pred[...,2:]>0).all()
    assert (pred>=0).all() and (pred<=1).all()
    loss,l1,gl=loss_fn(pred,target,mask); assert torch.isfinite(loss)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum()>0
    grads={}
    for name,param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(),'Non-finite parameter gradient'
            if name in ('patch.weight','position.0.weight','queries','blocks.0.linear1.weight','blocks.11.linear1.weight','readout.in_proj_weight','box_head.3.weight'):
                grads[name]=float(param.grad.norm()); assert grads[name]>0
    assert len(grads)==7
    old=model.patch.weight.detach().clone()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step(); torch.cuda.synchronize()
    update=float((model.patch.weight.detach()-old).norm()); assert update>0
    row=dict(batch_size=batch,output_shape=list(pred.shape),loss=float(loss.detach()),l1=float(l1.detach()),
        one_minus_giou=float(gl.detach()),parameters=sum(p.numel() for p in model.parameters()),
        gradient_norms=grads,input_gradient_rms=float(x.grad.square().mean().sqrt()),parameter_update_l2=update,
        forward_backward_update_seconds=time.perf_counter()-start,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    diagnostics.append(row); print('DIAGNOSTIC '+json.dumps(row),flush=True)
    del x,geometry,target,mask,pred,loss,l1,gl,old,optimizer,model
    torch.cuda.empty_cache()
summary['diagnostics']=diagnostics
save_json(out/'summary.json',summary)

# Select 16 different training patients; selection never consults validation scores.
rng=np.random.default_rng(SEED); indices=[]; seen=set()
for i in rng.permutation(len(train_rows)):
    patient=train_rows[int(i)]['patient']
    if patient not in seen:
        indices.append(int(i)); seen.add(patient)
    if len(indices)==16:break
assert len(indices)==16
save_json(run/'overfit_train_indices.json',indices)
small_rows=[train_rows[i] for i in indices]
small_data=tuple(d[indices] for d in train_data)
seed(SEED); model=JointModel().cuda()
optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.05)
small_gpu=tuple(t.cuda() for t in small_data)
before,_=evaluate(model,small_data,small_rows)
overfit_history=[dict(step=0,**before)]
passed=False
for step in range(1,args.overfit_steps+1):
    model.train(); optimizer.zero_grad(set_to_none=True)
    pred=model(small_gpu[0],small_gpu[1]); loss,small_l1,small_giou=loss_fn(pred,small_gpu[2],small_gpu[3])
    assert torch.isfinite(loss)
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
    if step%25==0 or step==args.overfit_steps:
        value,_=evaluate(model,small_data,small_rows)
        overfit_history.append(dict(step=step,**value))
        print('OVERFIT '+json.dumps(overfit_history[-1]),flush=True)
        save_csv(out/'overfit_history.csv',overfit_history)
        passed=value['loss']<=before['loss']*.5 and value['mean_iou']>=.60
        if step>=100 and passed:break
after,overfit_predictions=evaluate(model,small_data,small_rows)
checkpoint(run/'overfit.pt',model,steps=step,metrics=after)
summary['overfit']=dict(hands=16,distinct_patients=16,steps=step,before=before,after=after,
    relative_loss_reduction=1-after['loss']/before['loss'],gate_passed=bool(passed))
save_json(out/'summary.json',summary)
if not passed:
    summary['status']='OVERFIT_GATE_NOT_MET';save_json(out/'summary.json',summary)
    print('OVERFIT_GATE_NOT_MET',flush=True);sys.exit(2)
print('OVERFIT_GATE_PASSED',flush=True)
del model,optimizer,small_gpu,pred,loss,small_l1,small_giou
torch.cuda.empty_cache()

baseline_boxes=template(train_rows)
baseline=metrics(np.broadcast_to(baseline_boxes,(len(val_rows),15,4)),val_rows)
reference=dict(mean_iou=0.3516908521047162)
assert abs(baseline['mean_iou']-reference['mean_iou'])<1e-6
summary['validation_template']=baseline

# Fresh seed/model: the overfit checkpoint is never used to initialize this pilot.
seed(SEED);model=JointModel().cuda()
optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.05)
initial_val,_=evaluate(model,val_data,val_rows)
history=[];best=-1.;best_epoch=None
for epoch in range(1,args.pilot_epochs+1):
    start=time.monotonic();seed(SEED+epoch)
    warmup=min(3,max(1,args.pilot_epochs//5))
    progress=(epoch-warmup)/max(1,args.pilot_epochs-warmup)
    mult=epoch/warmup if epoch<=warmup else .1+.45*(1+math.cos(math.pi*progress))
    for group in optimizer.param_groups:group['lr']=.0003*mult
    torch.cuda.reset_peak_memory_stats()
    train_loss=train_epoch(model,loader(train_data,shuffle=True,epoch=epoch),optimizer,'cuda')
    value,boxes=evaluate(model,val_data,val_rows)
    row=dict(epoch=epoch,train_loss=train_loss,val_loss=value['loss'],val_mean_iou=value['mean_iou'],
        val_center_error_diagonal=value['center_error_diagonal'],lr=.0003*mult,
        seconds=time.monotonic()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    history.append(row);save_csv(out/'pilot_history.csv',history)
    if value['mean_iou']>best:
        best=value['mean_iou'];best_epoch=epoch
        checkpoint(run/'best.pt',model,epoch=epoch,metrics=value)
    print('PILOT '+json.dumps(row),flush=True)
checkpoint(run/'last.pt',model,epoch=epoch,metrics=value)
print('Pilot checkpoints saved. Run step2_uniform256_finish.py for validation controls.')
