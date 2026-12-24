"""Offline consistency check. Requires only the Python standard library."""
from pathlib import Path
from itertools import product
import hashlib,csv,json,math,statistics as st
if not __debug__: raise RuntimeError('Run without -O')
ROOT=Path(__file__).resolve().parents[1]
def read(root,file):
    with (root/file).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def eq(a,b):
    assert math.isclose(float(a),float(b),abs_tol=1e-10),(a,b)
def check(root,timing=True):
    methods=['uniform','edge','entropy']
    seeds=[17,29,42,73,101]
    budgets=[64,256]
    rows=read(root,'runs30.csv')
    runs={(r['method'],int(r['budget']),int(r['seed'])):r for r in rows}
    assert len(rows)==30 and set(runs)==set(product(methods,budgets,seeds))
    for r in rows:
        assert 1<=int(r['best_epoch'])<=50
        assert all(0<=float(r[c])<=1 for c in ['iou','hit'])
    rows=read(root,'summary5.csv')
    averages={(r['method'],int(r['budget'])):r for r in rows}
    assert len(rows)==6 and set(averages)==set(product(methods,budgets))
    for (m,b),r in averages.items():
        assert int(r['num_seeds'])==5
        for metric in ['iou','hit']:
            values=[float(runs[m,b,s][metric]) for s in seeds]
            eq(st.mean(values),r[metric])
            if metric=='iou': eq(st.stdev(values),r['sd'])
        eq(.6*float(r['finger'])+.4*float(r['wrist']),r['iou'])
    rows=read(root,'paired5.csv')
    keys=set(product(['edge-uniform','entropy-uniform','edge-entropy'],['64','256','256-64'],['all','finger','wrist']))
    assert len(rows)==27
    for r in rows:
        keys.remove((r['pair'],r['budget'],r['region']))
        a,d=r['pair'].split('-')
        col='iou' if r['region']=='all' else r['region']
        def delta(b): return float(averages[a,b][col])-float(averages[d,b][col])
        B=r['budget']
        eq(delta(256)-delta(64) if B=='256-64' else delta(int(B)),r['delta'])
        assert -2<=float(r['lower'])<=float(r['upper'])<=2 and 0<=int(r['wins'])<=5
        if col=='iou':
            def diff(b,s):return float(runs[a,b,s][col])-float(runs[d,b,s][col])
            ds=[diff(256,s)-diff(64,s) if B=='256-64' else diff(int(B),s) for s in seeds]
            assert sum(x>0 for x in ds)==int(r['wins'])
    if timing:
        trials=read(root,'latency_trials.csv')
        totals=read(root,'latency.csv')
        assert len(trials)==576 and len(totals)==6
        assert {(r['method'],int(r['budget'])) for r in totals}==set(averages)
        for r in totals:
            t=[x for x in trials if (x['method'],x['budget'])==(r['method'],r['budget'])]
            assert len(t)==int(r['trials'])==96
            ids={(int(x['repeat']),int(x['sample_rank'])) for x in t}
            assert ids==set(product(range(1,4),range(32)))
            for col in r:
                if col.startswith('median_'): eq(st.median(float(x[col[7:]]) for x in t),r[col])
    return runs
if __name__=='__main__':
    folder=ROOT/'reference_results'
    for file,digest in json.loads((folder/'checksums.json').read_text()).items():
        assert hashlib.sha256((folder/file).read_bytes()).hexdigest()==digest,file
    runs=check(folder)
    receipts=read(folder,'training_receipts.csv')
    assert len(receipts)==30
    assert {(r['method'],int(r['budget']),int(r['seed'])) for r in receipts}==set(runs)
    for r in receipts:
        key=(r['method'],int(r['budget']),int(r['seed']))
        assert int(r['wave'])==(1 if key[-1] in (17,29) else 2)
        assert int(r['epochs_completed'])==50 and r['best_epoch']==runs[key]['best_epoch']
        assert int(r['parameter_count'])==5620228
    print('PASS: reference hashes, 30 runs, 6 means and SDs, 27 contrasts, 576 timing trials')
