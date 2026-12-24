"""Paired online inference timing on one allocated GPU; no cached input tensors."""
import json
import os
import platform
import socket
import sys
import time
import numpy as np
import torch
from matrix_common import ROOT,RUNS,OUT,METHODS,BUDGETS,protocol,sha,save_json,save_csv,name
sys.path.insert(0,str(ROOT/'ram_nibi'))
from data_pipeline import JOINTS,_read_canvas,tokenize
from train import JointModel
os.umask(0o077)
p=protocol();assert (OUT/'test_exports_complete.json').is_file()
torch.set_num_threads(2);torch.set_float32_matmul_precision('high');torch.backends.cudnn.benchmark=False
assert torch.cuda.is_available() and torch.cuda.device_count()==1
manifest=json.loads((ROOT/'work/manifest.json').read_text())
conditions=[(m,b) for m in METHODS for b in BUDGETS]
models={}
for method,budget in conditions:
    state=torch.load(RUNS/name(method,budget,17)/'best.pt',map_location='cpu',weights_only=True)
    model=JointModel().cuda();model.load_state_dict(state['model']);model.eval();models[method,budget]=model
    del state
rng=np.random.default_rng(p['latency']['random_order_seed'])
sample=rng.choice(len(manifest['test']),size=p['latency']['sample_test_hands'],replace=False)
save_json(OUT/'private/latency_sample_indices.json',sample.tolist())

def sync():torch.cuda.synchronize()

@torch.inference_mode()
def timed(method,budget,row):
    sync();start=time.perf_counter()
    canvas,(w,h),(x0,y0,x1,y1),(sx,sy),(ox,oy)=_read_canvas(row['raw_image'])
    decoded=time.perf_counter()
    patches,geometry=tokenize(canvas,method,budget);tokenized=time.perf_counter()
    inputs=[torch.from_numpy(np.ascontiguousarray(a)).unsqueeze(0).cuda() for a in (patches,geometry)]
    sync();uploaded=time.perf_counter()
    prediction=models[method,budget](*inputs)
    sync();forwarded=time.perf_counter()
    boxes=prediction[0].cpu().numpy();sync()
    lo=(boxes[:,:2]-boxes[:,2:]/2)*512;hi=(boxes[:,:2]+boxes[:,2:]/2)*512
    xyxy=np.concatenate((lo,hi),axis=1)
    xyxy=(xyxy-np.asarray([ox,oy,ox,oy]))/np.asarray([sx,sy,sx,sy])+np.asarray([x0,y0,x0,y0])
    xyxy=np.clip(xyxy,0,np.asarray([w,h,w,h]))
    payload=[dict(joint=j,xyxy=b.tolist()) for j,b in zip(JOINTS,xyxy)]
    assert len(payload)==15 and np.isfinite(xyxy).all()
    end=time.perf_counter()
    return dict(bmp_to_canvas_ms=(decoded-start)*1000,tokenize_ms=(tokenized-decoded)*1000,
        h2d_ms=(uploaded-tokenized)*1000,forward_ms=(forwarded-uploaded)*1000,
        d2h_and_inverse_ms=(end-forwarded)*1000,canvas_to_cpu_boxes_ms=(end-decoded)*1000,
        bmp_to_original_cpu_boxes_ms=(end-start)*1000)

# First application call for each loaded model: no model warmup or application input cache.
first=[]
for i in rng.permutation(len(conditions)):
    method,budget=conditions[int(i)]
    first.append(dict(method=method,budget=budget,**timed(method,budget,manifest['test'][int(sample[0])])))
save_csv(OUT/'latency_first_call.csv',first)
# Warm only with training images, then always re-read/decode/tokenize each timed test input.
for method,budget in conditions:
    for i in range(p['latency']['warmups']):timed(method,budget,manifest['train'][i])
records=[]
for rep in range(p['latency']['repeats']):
    for rank,index in enumerate(sample):
        for c in rng.permutation(len(conditions)):
            method,budget=conditions[int(c)]
            records.append(dict(method=method,budget=budget,repeat=rep+1,sample_rank=rank,
                **timed(method,budget,manifest['test'][int(index)])))
fields=('bmp_to_canvas_ms','tokenize_ms','h2d_ms','forward_ms','d2h_and_inverse_ms','canvas_to_cpu_boxes_ms','bmp_to_original_cpu_boxes_ms')
summary=[]
for method,budget in conditions:
    selected=[r for r in records if r['method']==method and r['budget']==budget]
    row=dict(method=method,budget=budget,batch_size=1,trials=len(selected))
    for field in fields:
        values=[r[field] for r in selected]
        row['median_'+field]=float(np.median(values));row['p95_'+field]=float(np.quantile(values,.95))
    summary.append(row)
save_csv(OUT/'latency.csv',summary);save_csv(OUT/'latency_trials.csv',records)
cpu=platform.processor()
try:
    cpu=next(line.split(':',1)[1].strip() for line in open('/proc/cpuinfo') if line.startswith('model name'))
except (OSError,StopIteration):pass
device=torch.cuda.get_device_properties(0)
save_json(OUT/'latency_metadata.json',dict(status='LATENCY_COMPLETE',hostname=socket.gethostname(),cpu=cpu,
    hardware=device.name,memory_gib=device.total_memory/2**30,device_uuid=str(getattr(device,'uuid','unavailable')),
    pytorch=str(torch.__version__),cuda_build=torch.version.cuda,precision=p['precision'],batch=1,threads=2,
    sample_images=len(sample),repeats=p['latency']['repeats'],warmups=p['latency']['warmups'],all_six_on_same_allocated_device=True,
    online_tokenization=True,raw_BMP_decode_and_inverse_coordinates_included=True,
    first_call_definition='Model loaded and CUDA context initialized, first application call before warmups; excludes imports/weight loading',
    cache_caveat='No decoded canvas/token application cache. OS/NFS bytes may be cached and are not forcibly evicted. Conditions randomized per hand and repeat.',
    slurm_job_id=os.environ.get('SLURM_JOB_ID'),source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json')))
print('LATENCY_COMPLETE all6conditions sameGPU batch1 rawBMP_to_original15boxes',flush=True)
