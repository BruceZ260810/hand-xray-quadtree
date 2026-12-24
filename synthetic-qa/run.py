"""Exercise the production path on an isolated CPU fixture."""
import os, sys, subprocess, tempfile
from pathlib import Path
if not __debug__: raise RuntimeError("Assertions required")
src=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='ram-qa-') as temp:
    root=Path(temp).resolve()
    (root/'.synthetic').touch()
    env=dict(os.environ, RAM_PROJECT_ROOT=str(root),RAM_QA_BASE=str(root),
             RAM_EXPERIMENT_ID='cpu_fixture',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
             OPENBLAS_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',
             PYTHONPATH=os.pathsep.join([str(src/'synthetic-qa/windows') if os.name=='nt' else str(src),str(src/'ram_nibi'),str(src/'experiments'),os.getenv('PYTHONPATH','')]))
    def run(file,*args):
        print('Testing',file,flush=True)
        subprocess.run([sys.executable,'-B',str(src/file),*args],cwd=root,env=env,check=True)
    run('synthetic-qa/make_fixture.py')
    run('ram_nibi/data_pipeline.py','--raw',root/'raw','--work',root/'work')
    run('ram_nibi/cache_tokens.py','--work',root/'work')
    run('synthetic-qa/check_frozen.py')
    run('synthetic-qa/negative.py')
    if '--data-only' not in sys.argv:
        for stage in ('preflight','train','report'):
            run('experiments/matrix_'+stage+'.py')
        run('analysis/verify_matrix.py')
print('All requested synthetic checks passed.')

