"""Five-seed analysis adapted from the Nibi follow-up analyze.py."""
import json
import numpy as np
from matrix_common import ROOT, RUNS, OUT, METHODS, BUDGETS, SEEDS, protocol, name, save_csv
from results import joint_targets,per_joint_scores,load_predictions,covering_sides
from cache_tokens import get_tokens

p=protocol()
assert len(json.loads((OUT/'test_exports_complete.json').read_text())['exports'])==p['fits']
rows=json.loads((ROOT/'work/manifest.json').read_text())['test']
truth,mask=joint_targets(rows)
u,k,n=np.unique([r['patient'] for r in rows],return_inverse=True,return_counts=True)
assert mask.all() and len(u)==(2 if p['synthetic'] else 101)
boot=p['bootstrap']
draw=np.random.default_rng(boot['seed']).multinomial(len(u),np.full(len(u),1/len(u)),size=boot['replicates'])
W=draw[:,k]/(draw@n)[:,None]
fits,main,comparisons,regional,per_joint,allocation=[],[],[],[],[],[]
series={}
for b in BUDGETS:
    for m in METHODS:
        scores=[]
        sides=np.stack([covering_sides(get_tokens(row,m,b,ROOT/'work')[1],truth[i,:,:2])*512
                        for i,row in enumerate(rows)])
        for region,ix in [('all',slice(None)),('finger',slice(9)),('wrist',slice(9,None))]:
            v=sides[:,ix]
            allocation.append(dict(method=m,budget=b,region=region,mean_leaf_side_px=v.mean(),
                              median_leaf_side_px=np.median(v),count=v.size))
        for s in SEEDS:
            cfg=json.loads((RUNS/name(m,b,s)/'training_complete.json').read_text())
            assert cfg['epochs_completed']==p['epochs']
            a=load_predictions(RUNS,m,b,s,'test',rows)
            z=per_joint_scores(a,truth,mask)
            scores.append(z)
            fits.append(dict(method=m,budget=b,seed=s,iou=z[:,:,0].mean(),hit=z[:,:,2].mean(),best_epoch=cfg['best_epoch']))
            regional.append(dict(method=m,budget=b,seed=s,finger=z[:,:9,0].mean(),wrist=z[:,9:,0].mean()))
        z=np.stack(scores)
        series[m,b]=z[:,:,:,0]
        for j,site in enumerate(p['joints']):
            per_joint.append(dict(method=m,budget=b,joint=site,iou=z[:,:,j,0].mean()))
        main.append(dict(num_seeds=len(SEEDS),method=m,budget=b,iou=z[:,:,:,0].mean(),
                         sd=z[:,:,:,0].mean((1,2)).std(ddof=1),hit=z[:,:,:,2].mean(),
                         finger=z[:,:,:9,0].mean(),wrist=z[:,:,9:,0].mean()))
for a,d in [('edge','uniform'),('entropy','uniform'),('edge','entropy')]:
    diffs={b:series[a,b]-series[d,b] for b in BUDGETS}
    diffs['256-64']=diffs[256]-diffs[64]
    for b,z in diffs.items():
        for r,sl in [('all',slice(None)),('finger',slice(9)),('wrist',slice(9,None))]:
            h=z[:,:,sl].mean(2)
            v=h.mean(0)
            ci=np.quantile(W@v,[.025,.975])
            comparisons.append(dict(num_seeds=len(SEEDS),pair=a+'-'+d,budget=b,region=r,
                                    delta=v.mean(),lower=ci[0],upper=ci[1],wins=int((h.mean(1)>0).sum())))
for file,data in [('runs30',fits),('summary5',main),('paired5',comparisons),('regions_by_seed',regional),
                  ('joints5',per_joint),('allocation',allocation)]:
    save_csv(OUT/(file+'.csv'),data)
print('Analysis complete:',len(fits),'fits,',len(comparisons),'contrasts')
