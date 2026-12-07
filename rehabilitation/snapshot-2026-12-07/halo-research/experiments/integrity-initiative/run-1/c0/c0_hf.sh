#!/bin/bash
# Run-1 rung C0, Hugging Face Jobs half: the same container script on one RTX PRO 6000 (a judged hardware type), in a
# plain python:3.12-slim image that installs Halo's pins itself. Output lands in the private halo-runs bucket.
#   ./c0_hf.sh            prints the job id; follow with: hf jobs logs <id>
set -euo pipefail
cd "$(dirname "$0")"
HF_TOKEN=$(grep -m1 "^HF_TOKEN=" ~/Work/halo-private/.env | cut -d= -f2- | tr -d "\"'")
export HF_TOKEN
STAGE=$(./c0_stage.sh "${TMPDIR:-/tmp}/run1-c0-stage-$$")
hf jobs run --detach --flavor rtx-pro-6000 --timeout 45m --name run1-c0-rtxpro --label experiment=run-1 --label rung=c0 \
  -v "$STAGE:/code:ro" -v hf://buckets/parkerbrowndev/halo-runs:/out \
  python:3.12-slim bash /code/c0_train.sh /out/run-1/c0/hf-rtx-pro-6000 hf-rtx-pro-6000
