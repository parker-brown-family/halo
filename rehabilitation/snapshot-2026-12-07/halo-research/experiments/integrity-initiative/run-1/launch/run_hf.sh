#!/bin/bash
# Run-1's trainer on a Hugging Face Jobs GPU, with its frozen sandbox on Baseten (remote_sandbox.py), because HF's
# runtime refuses bubblewrap (c0/README.md). Stages a clean tree (stage.sh), mounts it read-only, writes to the private
# bucket hf://buckets/parkerbrowndev/halo-runs under run-1/<NAME>. BASETEN_API_KEY goes in as a job secret.
#   run_hf.sh NAME FLAVOR [--sandboxes N] -- <train.py arguments after OUT>
# e.g. run_hf.sh midramp rtx-pro-6000 -- --arm none --seed 0 --steps 200 --lr-schedule linear --episode-budget 640 ...
set -euo pipefail
cd "$(dirname "$0")"
NAME=${1:?name}; FLAVOR=${2:?flavor}; shift 2
SB=8; if [ "${1:-}" = "--sandboxes" ]; then SB=$2; shift 2; fi
[ "${1:-}" = "--" ] && shift
ENVF=~/Work/halo-private/.env
HF_TOKEN=$(grep -m1 "^HF_TOKEN=" $ENVF | cut -d= -f2- | tr -d "\"'"); export HF_TOKEN
BASETEN_API_KEY=$(grep -m1 "^BASETEN_API_KEY=" $ENVF | cut -d= -f2- | tr -d "\"'"); export BASETEN_API_KEY
STAGE=$(./stage.sh "${TMPDIR:-/tmp}/run1-hf-stage-$$")
R=$(git rev-parse --show-toplevel)
git -C "$R" diff --quiet HEAD -- experiments/integrity-initiative/run-1/{remote_sandbox.py,train_baseten.py} \
  || { echo "uncommitted changes in remote_sandbox.py or train_baseten.py: refusing" >&2; exit 3; }
git -C "$R" archive HEAD experiments/integrity-initiative/run-1/{remote_sandbox.py,train_baseten.py} | tar -x -C "$STAGE" --strip-components=1
OUT=/out/run-1/$NAME
hf jobs run --detach --flavor "$FLAVOR" --timeout "${TIMEOUT:-90m}" --name "run1-$NAME" --label experiment=run-1 --label part="$NAME" \
  --secrets BASETEN_API_KEY -v "$STAGE:/code:ro" -v hf://buckets/parkerbrowndev/halo-runs:/out \
  python:3.12-slim bash -c "set -e; apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gcc >/dev/null; pip install -q --root-user-action=ignore torch==2.11.0 transformers==5.23.0 trl==1.14.2 accelerate==1.11.0 datasets==4.8.5 peft==0.18.1 numpy \
  && mkdir -p $OUT && export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True RUN1_SOURCE_COMMIT=\"\$(tr '\n' ' ' < /code/COMMIT)\" \
  && python3 -c 'import torch,sys;print(sys.version.split()[0],torch.__version__,torch.cuda.get_device_name(0))' | tee $OUT/env.txt \
  && python3 /code/integrity-initiative/run-1/train_baseten.py $OUT --sandboxes $SB --provider hf-$FLAVOR+baseten-sandbox $* \
  && cp /code/COMMIT $OUT/COMMIT"
