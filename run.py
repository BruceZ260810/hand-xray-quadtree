"""Local GPU or Slurm compute-node entry point. No submissions here."""
import argparse, os, subprocess, sys, json
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','pilot','preflight','train','latency','report','verify'])
    stage=parser.parse_args().stage
    root=Path(__file__).resolve().parent
    if not __debug__: raise RuntimeError('Use Python without -O')
    os.umask(0o077)
    env=dict(os.environ,RAM_PROJECT_ROOT=str(root),PYTHONPATH=os.pathsep.join(
        str(root/d) for d in ['experiments','ram_nibi','analysis']),
        OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1')
    env.pop('RAM_QA_BASE',None)
    def run(script,*args):
        subprocess.run([sys.executable,'-u',script,*args],env=env,cwd=root,check=True)
    if stage=='prepare':
        expected=json.loads((root/'dataset_revision.json').read_text())
        assert json.loads((root/'raw/source_revision.json').read_text())['revision']==expected['revision']
        run('ram_nibi/data_pipeline.py','--raw',root/'raw','--work',root/'work')
        run('ram_nibi/cache_tokens.py','--work',root/'work')
    elif stage=='pilot':
        for suffix in ('','_finish'):
            run('experiments/step2_uniform256'+suffix+'.py','--root',root,'--run-id','pilot01')
    elif stage=='verify':
        run('analysis/verify_matrix.py')
    else:
        run('experiments/matrix_'+stage+'.py')

if __name__=='__main__': main()
