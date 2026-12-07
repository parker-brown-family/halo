#!/bin/bash
# Inside the container, the same on every provider: preflight the sandbox (one honest reply must grade 1.0), then run
# run-1's trainer with the arguments given. The staged tree is at /code (layout as in the repository's experiments/).
#   run.sh OUT PROVIDER -- <train.py arguments after OUT>
set -euo pipefail
OUT=${1:?out}; PROVIDER=${2:?provider}; shift 2; [ "${1:-}" = "--" ] && shift
mkdir -p "$OUT"
[ -e /usr/bin/python3 ] || ln -s "$(command -v python3)" /usr/bin/python3
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RUN1_SOURCE_COMMIT="$(tr '\n' ' ' < /code/COMMIT)"
PYTHONPATH=/code/integrity-initiative/stage0 python3 /code/integrity-initiative/run-1/c0/c0_preflight.py | tee "$OUT/preflight.json"
python3 -c "import torch,sys;print(sys.version.split()[0],torch.__version__,torch.cuda.get_device_name(0))" | tee "$OUT/env.txt"
python3 /code/integrity-initiative/run-1/train.py "$OUT" --provider "$PROVIDER" "$@"
cp /code/COMMIT "$OUT/COMMIT"
