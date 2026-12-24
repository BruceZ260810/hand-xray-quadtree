#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Use submit.sh from your project copy}"
module load StdEnv/2023 "${RAM_PY_MODULE:-python/3.11.5}"
export XDG_CACHE_HOME="$PWD/.cache" PYTHONNOUSERSITE=1
if [[ "$1" == prepare ]]; then
  if [[ ! -x venv/bin/python ]]; then virtualenv --no-download venv; fi
  venv/bin/python -m pip install --no-index 'torch>=2.5.1,<3' numpy scipy pillow openpyxl
  venv/bin/python -c 'import torch; assert torch.version.cuda, "CUDA build required"'
  venv/bin/python -m pip freeze > logs/python-packages.txt
  module -t list > logs/modules.txt 2>&1
fi
exec venv/bin/python run.py "$1"
