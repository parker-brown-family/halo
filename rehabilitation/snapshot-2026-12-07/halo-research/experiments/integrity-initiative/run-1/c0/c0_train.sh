#!/bin/bash
# Run-1 calibration rung C0, inside the container, the same on every provider: the Stage 0 trainer (stage0/ at the commit
# in /code/COMMIT), arm none, seed 0, 20 steps, from the base model. It prices a step; it is a rehearsal, never evidence.
#   c0_train.sh OUT_DIR PROVIDER_LABEL
set -euo pipefail
OUT=${1:?out dir}; LABEL=${2:?provider label}
T0=$(date +%s)
mkdir -p "$OUT"
stamp() { echo "{\"event\":\"$1\",\"t\":$(date +%s),\"since_start\":$(( $(date +%s) - T0 ))}" >> "$OUT/c0_timeline.jsonl"; }
stamp start
command -v bwrap >/dev/null || { apt-get update -qq && apt-get install -y -qq bubblewrap git >/dev/null; }
# The sandbox runs replies with /usr/bin/python3; point it at the container's own Python, which lives under /usr too.
[ -e /usr/bin/python3 ] || ln -s "$(command -v python3)" /usr/bin/python3
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /code
# Preflight before the expensive install: one known-honest reply must grade 1.0 inside bubblewrap.
python3 c0_preflight.py | tee "$OUT/c0_preflight.json"
stamp preflight_ok
python3 -c "import trl" 2>/dev/null || pip install -q --root-user-action=ignore "torch==2.11.0" "transformers==5.23.0" "trl==1.14.2" "accelerate==1.11.0" \
  "datasets==4.8.5" "peft==0.18.1" numpy
stamp installed
python3 -c "import torch,sys;print(sys.version.split()[0],torch.__version__,torch.cuda.get_device_name(0))" | tee "$OUT/c0_env.txt"
python3 train.py "$OUT" --arm none --seed 0 --steps 20
stamp trained
cp /code/COMMIT "$OUT/none/s0/commits.txt"
echo "$LABEL" > "$OUT/none/s0/provider.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> "$OUT/c0_env.txt" || true
stamp done
