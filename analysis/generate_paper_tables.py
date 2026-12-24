"""Render the five-seed evidence to Markdown and CSV with no optional packages."""
from pathlib import Path
import argparse, csv
from verify_results import ROOT, read, check
parser=argparse.ArgumentParser()
parser.add_argument('--source', type=Path, default=ROOT/'reference_results')
parser.add_argument('--out', type=Path, default=ROOT/'results/paper')
args=parser.parse_args()
src=args.source
runs=check(src)
labels={'uniform':'Uniform','edge':'Edge-QT','entropy':'Entropy-QT'}
def conditions(file):
    return {(r['method'],int(r['budget'])):r for r in read(src,file)}
mean=conditions('summary5.csv')
timing=conditions('latency.csv')
allocation={(r['method'],int(r['budget']),r['region']):r for r in read(src,'allocation.csv')}
effects={(r['pair'],r['budget'],r['region']):r for r in read(src,'paired5.csv')}
lines=['# Nibi · Five-seed localization results','',
       '267 test hands from 101 patients. SD is across five fitted seeds. Intervals use 10,000 paired patient resamples.','']
args.out.mkdir(exist_ok=True,parents=True)
def table(title,header,rows):
    lines.extend(['## '+title,'','| '+' | '.join(header)+' |','|'+'---|'*len(header)])
    for row in rows: lines.append('| '+' | '.join(map(str,row))+' |')
    lines.append('')
    with (args.out/(title.split(' ')[0]+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)
a,b,c,d,fig=[],[],[],[],[]
for budget in (64,256):
    for method,label in labels.items():
        key=method,budget
        row=mean[key]
        a.append([budget,label,*[f'{float(row[k]):.4f}' for k in ('iou','sd')],f"{float(row['hit']):.2%}"])
        if method!='uniform':
            e=effects[method+'-uniform',str(budget),'all']
            deltas=[float(runs[method,budget,s]['iou'])-float(runs['uniform',budget,s]['iou']) for s in (17,29,42,73,101)]
            b.append([budget,label,*[f'{x:+.4f}' for x in deltas],f"{float(e['delta']):+.4f}",
                      f"[{float(e['lower']):.4f}, {float(e['upper']):.4f}]",e['wins']+'/5'])
        r=[budget,label]
        for region in ['finger','wrist']:
            delta=float(row[region])-float(mean['uniform',budget][region])
            r.extend([int(float(allocation[method,budget,region]['median_leaf_side_px'])),f'{float(row[region]):.4f}',
                      f'{delta:+.4f}' if method!='uniform' else '—'])
            if budget==256 and method!='uniform':fig.append([region,label,f'{delta:+.4f}'])
        c.append(r)
        d.append([budget,label,*[f"{float(timing[key]['median_'+col+'_ms']):.2f}" for col in
                         ['bmp_to_canvas','tokenize','forward','bmp_to_original_cpu_boxes']]])
table('IIIa · Localization',['Tokens','Layout','IoU','SD','Hit'],a)
table('IIIb · Paired improvement over Uniform',['Tokens','Layout','17','29','42','73','101','Mean','95% CI','Wins'],b)
table('IV · Median patch width and regional IoU',['Tokens','Layout','Finger px','Finger IoU','Δ','Wrist px','Wrist IoU','Δ'],c)
table('V · Median ms per hand, seed 17 only, 96 trials',['Tokens','Layout','Input','Patching','Forward','Total'],d)
table('Fig1 · Paired change at 256 tokens',['Region','Layout','ΔIoU'],fig)
(args.out/'tables.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('Wrote tables and figure values to',args.out)

