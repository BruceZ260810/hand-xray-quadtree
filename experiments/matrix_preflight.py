"""Freeze the formal protocol; check three validation examples before training."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
import os
import sys
import numpy as np
import torch
from PIL import Image,ImageDraw
from matrix_common import QA,ROOT,RUNS,OUT,METHODS,BUDGETS,SEEDS,sha,save_json,save_torch,state_hash
os.umask(0o077)
sys.path.insert(0,str(ROOT/'ram_nibi'))
from data_pipeline import JOINTS,load_canvas,tokenize
from cache_tokens import dataset_key,get_tokens
from train import JointModel,seed_all
from results import covering_sides

RUNS.mkdir(parents=True,exist_ok=False);OUT.mkdir(parents=True,exist_ok=False)
(OUT/'private').mkdir();(RUNS/'initial').mkdir()
manifest=json.loads((ROOT/'work/manifest.json').read_text())
source=Path(__file__).resolve().parents[1]
counts=tuple(len(manifest[k]) for k in ('train','val','test'))
assert counts==((8,4,4) if QA else (793,140,267))
groups=[{r['patient'] for r in manifest[k]} for k in ('train','val','test')]
assert all(not groups[i]&groups[j] for i,j in [(0,1),(1,2),(0,2)])
assert len(groups[-1])==(2 if QA else 101)
assert all(len(r['mask'])==15 and all(r['mask']) and len(r['boxes'])==15 for rows in manifest.values() for r in rows)
assert json.loads((ROOT/'work/audit.json').read_text())['joints']==list(JOINTS)
revision='synthetic'
if not QA:
    revision=json.loads((ROOT/'raw/source_revision.json').read_text())['revision']
    assert revision==json.loads((source/'dataset_revision.json').read_text())['revision']
core=['ram_nibi/'+f+'.py' for f in ('train','results','cache_tokens','data_pipeline')]
core+=['experiments/matrix_'+f+'.py' for f in ('common','preflight','train','latency','report')]
p=dict(experiment=RUNS.name,frozen_at_utc=datetime.now(timezone.utc).isoformat(),source_revision=revision,synthetic=QA,
    manifest_sha256=sha(ROOT/'work/manifest.json'),
    core_source_sha256={rel:sha(source/rel) for rel in core},data_cache_key=dataset_key(str(ROOT/'work')),
    methods=list(METHODS),budgets=list(BUDGETS),seeds=list(SEEDS),fits=len(SEEDS)*6,
    architecture=dict(width=192,layers=12,heads=3,queries=15,parameter_count=5620228,pretrained=False),
    joints=list(JOINTS),image_tokens_exclude_15_joint_queries=True,
    canvas=512,patch_samples=[16,16],leaf_minimum_px=16,splits_by_budget={'64':21,'256':85},
    block_rules=dict(uniform='8x8 or 16x16 equal grid',edge='Gaussian sigma1; Sobel; 4-direction NMS; thresholds35/90; 8-connected hysteresis; split largest valid-region edge-pixel count',
        entropy='fixed 32 bins on uint8 (value >> 3); score=valid intersection pixel count times Shannon entropy in bits',
        valid_region='nonzero rectangular image extent in the shared 512 canvas; exterior padding excluded from scores; all canvas leaves still sampled',
        ties='larger side first, then top-to-bottom y and left-to-right x',sampler='shared area-mean downsample each square to 16x16, float32 /255',
        geometry='shared cx,cy,side normalized by512; same Fourier position/scale encoder',labels_used_for_splitting=False),
    epochs=1 if QA else 50,batch_size=16,workers=0,augmentation='none beyond frozen crop/scale/pad',
    optimizer=dict(name='AdamW',lr=.0003,weight_decay=.05,clip_norm=1.,warmup_epochs=3,cosine_lr_floor=.1),
    loss=dict(l1=5,giou=2,identity_matching='fixed category-to-query, mask-normalized'),
    model_selection='max official validation mean IoU; earliest epoch wins ties; no early stopping; all50epochs',
    test_policy='test predictions only after all 30 training fits complete; no changes based on test results',
    bootstrap=dict(replicates=10000,seed=2026,unit='center+normalized patient; carry all hands, visits and joints together',
        paired=True,seed_reporting='all five seeds separately; seed_mean averages metrics, not boxes; intervals condition on these seeds',
        contrasts='QT minus Uniform at each budget; plus (QT-Uniform)256 - (QT-Uniform)64'),
    latency=dict(batch_size=1,sample_test_hands=32,repeats=3,warmups=5,random_order_seed=2026,
        output='15 named boxes restored to original BMP pixel xyxy on CPU',
        endpoints='raw BMP decode+shared canvas transform+online tokenize+H2D+forward+D2H+inverse coordinates',
        no_precomputed_inputs=True,first_call='model-loaded, before warmup; excludes process startup and weight loading',
        storage_caveat='OS/NFS cache not evicted; application never reuses decoded images or tokens'),
    precision='fp32 tensors with torch float32_matmul_precision=high (TF32 permitted), shared across all conditions',
    software=dict(python=sys.version.split()[0],torch=str(torch.__version__),cuda_build=torch.version.cuda,numpy=np.__version__),
    initial_state_sha256={},order_sha256={})
for seed in SEEDS:
    seed_all(seed);model=JointModel();assert sum(t.numel() for t in model.parameters())==5620228
    state=model.state_dict();p['initial_state_sha256'][str(seed)]=state_hash(state)
    save_torch(RUNS/'initial'/f'seed{seed}.pt',{'model':state,'seed':seed,'state_sha256':p['initial_state_sha256'][str(seed)]})
    orders=np.stack([np.random.default_rng(seed+epoch).permutation(len(manifest['train'])) for epoch in range(1,p['epochs']+1)]).astype(np.int32)
    np.save(RUNS/'initial'/f'orders_s{seed}.npy',orders,allow_pickle=False)
    p['order_sha256'][str(seed)]=sha(RUNS/'initial'/f'orders_s{seed}.npy')
    del model,state
save_json(OUT/'protocol.json',p)
rows=manifest['val'];indices=[0,len(rows)//2,len(rows)-1]
checks=[];differences=Counter()
for example,index in enumerate(indices,1):
    row=rows[index];canvas=load_canvas(row)
    montage=Image.new('RGB',(3*512,2*540),'white');geometries={}
    for bi,budget in enumerate(BUDGETS):
        for mi,method in enumerate(METHODS):
            patches,geometry=tokenize(canvas,method,budget)
            cached_p,cached_g=get_tokens(row,method,budget,ROOT/'work')
            assert np.array_equal(patches,cached_p) and np.array_equal(geometry,cached_g)
            side=np.rint(geometry[:,2]*512).astype(int)
            lower=np.rint((geometry[:,:2]-geometry[:,2:]/2)*512).astype(int)
            assert len(side)==budget and np.all(side>=16) and np.all((side&(side-1))==0)
            coverage=np.zeros((512,512),dtype=np.uint16)
            for (x,y),s in zip(lower,side):
                assert x>=0 and y>=0 and x+s<=512 and y+s<=512 and x%s==0 and y%s==0
                coverage[y:y+s,x:x+s]+=1
            assert np.all(coverage==1) and int(np.sum(side.astype(np.int64)**2))==512*512
            geometries[method,budget]=geometry
            covering=covering_sides(geometry,np.asarray(row['boxes'])[:,:2])*512
            panel=Image.fromarray(canvas).convert('RGB');draw=ImageDraw.Draw(panel)
            for (x,y),s in zip(lower,side):draw.rectangle((x,y,x+s-1,y+s-1),outline='#508b9a',width=1)
            for cx,cy,w,h in np.asarray(row['boxes'])*512:
                draw.rectangle((cx-w/2,cy-h/2,cx+w/2,cy+h/2),outline='#40ed80',width=1)
            montage.paste(panel,(mi*512,bi*540+28))
            ImageDraw.Draw(montage).text((mi*512+5,bi*540+5),f'{method}-{budget} | validation example {example} | green GT',fill='black')
            checks.append(dict(example=example,method=method,budget=budget,leaves=len(side),
                leaf_side_counts={str(k):v for k,v in sorted(Counter(side.tolist()).items())},
                finger_median_side_px=float(np.median(covering[:9])),wrist_median_side_px=float(np.median(covering[9:])),
                coverage_exactly_once=True,cache_matches_online=True))
        for method in ('edge','entropy'):
            differences[f'{method}_{budget}_differs_uniform']+=int(not np.array_equal(geometries[method,budget],geometries['uniform',budget]))
        differences[f'edge_entropy_{budget}_differ']+=int(not np.array_equal(geometries['edge',budget],geometries['entropy',budget]))
    montage.save(OUT/'private'/f'preflight_validation_example{example}.png')
assert all(value>0 for value in differences.values()),'Strategies did not produce distinct geometry on validation examples'
save_json(OUT/'preflight.json',dict(status='PREFLIGHT_PASSED',examples=3,validation_indices=indices,
    checks=checks,geometry_difference_counts=dict(differences),protocol_sha256=sha(OUT/'protocol.json'),raw_data_modified=False))
print('PREFLIGHT_PASSED '+json.dumps(dict(geometry_difference_counts=dict(differences),conditions=6,examples=3,labels_used_for_splitting=False)),flush=True)
