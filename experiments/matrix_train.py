"""Thirty frozen, paired training fits; defer test export until every fit is complete."""
import json
import math
import os
import sys
import time
import numpy as np
import torch
from matrix_common import QA,ROOT,RUNS,OUT,METHODS,BUDGETS,SEEDS,protocol,sha,save_json,save_csv,save_torch,state_hash,preload,make_loader,metrics,name,cpu_tree
sys.path.insert(0,str(ROOT/'ram_nibi'))
from train import JointModel,seed_all,train_epoch,predict,save_predictions
from cache_tokens import dataset_key
os.umask(0o077)
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','2')))
torch.set_float32_matmul_precision('high');torch.backends.cudnn.benchmark=False
device='cpu' if QA else 'cuda'
if not QA: assert torch.cuda.is_available() and torch.cuda.device_count()==1
p=protocol();protocol_sha=sha(OUT/'protocol.json')
assert json.loads((OUT/'preflight.json').read_text())['status']=='PREFLIGHT_PASSED'
assert dataset_key(str(ROOT/'work'))==p['data_cache_key']
manifest=json.loads((ROOT/'work/manifest.json').read_text());train_rows=manifest['train'];val_rows=manifest['val']
assert not ({r['patient'] for r in train_rows}&{r['patient'] for r in val_rows})

def fit(method,budget,seed,data,validation):
    directory=RUNS/name(method,budget,seed);directory.mkdir(exist_ok=True)
    cfg=dict(protocol_sha256=protocol_sha,method=method,budget=budget,seed=seed,
             initial_state_sha256=p['initial_state_sha256'][str(seed)],epochs=p['epochs'],
             train_order_sha256=p['order_sha256'][str(seed)],manifest_sha256=p['manifest_sha256'])
    cfgpath=directory/'config.json'
    if cfgpath.exists():assert json.loads(cfgpath.read_text())==cfg,'Run protocol changed'
    else:save_json(cfgpath,cfg)
    done=directory/'training_complete.json'
    if done.exists():
        record=json.loads(done.read_text());assert record['config']==cfg
        assert (directory/'best.pt').is_file() and (directory/'val_predictions.npz').is_file()
        print('FIT_REUSED '+name(method,budget,seed),flush=True);return record
    seed_all(seed);torch.cuda.manual_seed_all(seed)
    initial=torch.load(RUNS/'initial'/f'seed{seed}.pt',map_location='cpu',weights_only=True)
    assert state_hash(initial['model'])==cfg['initial_state_sha256']
    model=JointModel().to(device);model.load_state_dict(initial['model']);del initial
    assert sum(t.numel() for t in model.parameters())==p['architecture']['parameter_count']
    optimizer=torch.optim.AdamW(model.parameters(),lr=p['optimizer']['lr'],weight_decay=p['optimizer']['weight_decay'])
    history=[];epoch0=0;best_score=-1.;best_epoch=0;best_model=None;best_metrics=None
    checkpoint=directory/'last.pt'
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=True);assert state['config']==cfg
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        epoch0=state['epoch'];history=state['history'];best_score=state['best_score'];best_epoch=state['best_epoch']
        best_model=state['best_model'];best_metrics=state['best_metrics'];del state
        save_torch(directory/'best.pt',dict(model=best_model,epoch=best_epoch,config=cfg,metrics=best_metrics))
        print(f'RESUME {name(method,budget,seed)} epoch={epoch0}',flush=True)
    order_path=RUNS/'initial'/f'orders_s{seed}.npy';assert sha(order_path)==cfg['train_order_sha256']
    orders=np.load(order_path,allow_pickle=False)
    validate=make_loader(validation,p['batch_size'])
    for epoch in range(epoch0+1,p['epochs']+1):
        seed_all(seed+epoch);torch.cuda.manual_seed_all(seed+epoch)
        warmup=p['optimizer']['warmup_epochs'];progress=(epoch-warmup)/(p['epochs']-warmup)
        mult=epoch/warmup if epoch<=warmup else .1+.45*(1+math.cos(math.pi*progress))
        lr=p['optimizer']['lr']*mult
        for group in optimizer.param_groups:group['lr']=lr
        if not QA: torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        loss=train_epoch(model,make_loader(data,p['batch_size'],orders[epoch-1]),optimizer,device)
        boxes,_=predict(model,validate,device);score=metrics(boxes,val_rows)
        row=dict(epoch=epoch,train_loss=loss,val_mean_iou=score['mean_iou'],
            val_center_error_diagonal=score['center_error_diagonal'],val_iou_ge_0_5=score['iou_ge_0_5'],lr=lr,
            seconds=time.monotonic()-start,peak_allocated_mib=0 if QA else torch.cuda.max_memory_allocated()/2**20,
            peak_reserved_mib=0 if QA else torch.cuda.max_memory_reserved()/2**20)
        history.append(row);save_csv(directory/'history.csv',history)
        if score['mean_iou']>best_score:
            best_score=score['mean_iou'];best_epoch=epoch;best_metrics=score;best_model=cpu_tree(model.state_dict())
            save_torch(directory/'best.pt',dict(model=best_model,epoch=best_epoch,config=cfg,metrics=best_metrics))
        if not QA and (epoch%10==0 or epoch==p['epochs']):
            save_torch(checkpoint,dict(config=cfg,epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),
                history=history,best_score=best_score,best_epoch=best_epoch,best_model=best_model,best_metrics=best_metrics))
        print('EPOCH '+json.dumps(dict(condition=name(method,budget,seed),**row)),flush=True)
    model.load_state_dict(best_model);boxes,_=predict(model,validate,device);final_metrics=metrics(boxes,val_rows)
    assert abs(final_metrics['mean_iou']-best_score)<1e-5
    save_predictions(directory/'val_predictions.npz',val_rows,boxes)
    record=dict(config=cfg,status='TRAINING_COMPLETE',best_epoch=best_epoch,best_validation=final_metrics,
        epochs_completed=len(history),parameter_count=sum(t.numel() for t in model.parameters()),
        train_images=len(train_rows),val_images=len(val_rows),test_evaluated_during_fit=False,
        peak_allocated_mib=max(r['peak_allocated_mib'] for r in history),
        peak_reserved_mib=max(r['peak_reserved_mib'] for r in history),
        training_epoch_seconds=sum(r['seconds'] for r in history),gpu="CPU fixture" if QA else torch.cuda.get_device_name(0),
        slurm_job_id=os.environ.get('SLURM_JOB_ID'))
    save_json(done,record);print('FIT_COMPLETE '+json.dumps(dict(condition=name(method,budget,seed),best_epoch=best_epoch,best_val_iou=best_score)),flush=True)
    return record

records=[]
for method in METHODS:
    for budget in BUDGETS:
        data=preload(train_rows,method,budget);validation=preload(val_rows,method,budget)
        for seed in SEEDS:
            records.append(fit(method,budget,seed,data,validation));torch.cuda.empty_cache()
        del data,validation
assert len(records)==p["fits"] and all(r['epochs_completed']==p['epochs'] for r in records)
protocol()
save_json(OUT/'matrix_training_complete.json',dict(status='ALL_30_TRAINING_FITS_COMPLETE',protocol_sha256=protocol_sha,
    runs=records,test_evaluation_started=False))
print('ALL_30_TRAINING_FITS_COMPLETE',flush=True)

# All checkpoint choices are now frozen. Test labels never change training or selection.
test_rows=manifest['test'];exports=[]
for method in METHODS:
    for budget in BUDGETS:
        test_data=preload(test_rows,method,budget)
        for seed in SEEDS:
            directory=RUNS/name(method,budget,seed)
            state=torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
            assert state['config']['protocol_sha256']==protocol_sha
            model=JointModel().to(device);model.load_state_dict(state['model']);del state
            boxes,_=predict(model,make_loader(test_data,p['batch_size']),device)
            assert boxes.shape==(len(test_rows),15,4) and np.isfinite(boxes).all()
            save_predictions(directory/'test_predictions.npz',test_rows,boxes)
            exports.append(dict(condition=name(method,budget,seed),hands=len(test_rows),boxes=len(test_rows)*15,
                degenerate_boxes=int(np.count_nonzero(np.any(boxes[...,2:]<=0,axis=-1)))))
            print('TEST_EXPORT '+name(method,budget,seed),flush=True)
            del model,boxes;torch.cuda.empty_cache()
        del test_data
save_json(OUT/'test_exports_complete.json',dict(status='ALL_30_TEST_EXPORTS_COMPLETE',exports=exports,
    selection_policy='All models and best validation epochs were frozen before test export',protocol_sha256=protocol_sha))
print('MATRIX_TRAIN_AND_TEST_EXPORT_COMPLETE',flush=True)
