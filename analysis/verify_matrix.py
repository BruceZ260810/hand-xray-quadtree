"""Recheck the new run using private validation and test exports."""
import csv,json
import numpy as np
from matrix_common import ROOT,OUT,RUNS,SEEDS,QA,name,protocol,sha
from results import load_predictions,joint_targets,per_joint_scores
from verify_results import check

p=protocol()
data=json.loads((ROOT/'work/manifest.json').read_text())
summary=check(OUT,timing=not QA)
for (m,b,s),run in summary.items():
    folder=RUNS/name(m,b,s)
    cfg=json.loads((folder/'config.json').read_text())
    assert cfg['protocol_sha256']==sha(OUT/'protocol.json')
    assert cfg['train_order_sha256']==p['order_sha256'][str(s)]
    assert cfg['initial_state_sha256']==p['initial_state_sha256'][str(s)]
    assert cfg['train_order_sha256']==sha(RUNS/'initial'/f'orders_s{s}.npy')
    with (folder/'history.csv').open() as f: hist=list(csv.DictReader(f))
    assert [int(r['epoch']) for r in hist]==list(range(1,p['epochs']+1))
    assert all(np.isfinite(float(r[k])) for r in hist for k in ('train_loss','val_mean_iou','lr'))
    vals=[float(r['val_mean_iou']) for r in hist]
    assert int(run['best_epoch'])==1+np.argmax(vals)
    for split in ['val','test']:
        rows=data[split]
        z=per_joint_scores(load_predictions(RUNS,m,b,s,split,rows),*joint_targets(rows))
        assert np.isclose(z[:,:,0].mean(),max(vals) if split=='val' else float(run['iou']),atol=1e-7)
        if split=='test': assert np.isclose(z[:,:,2].mean(),float(run['hit']))
print('PASS: 30 fits,',30*p['epochs'],'epochs, 60 prediction sets')
