#!/bin/bash
# Design A v2's held-out gate, generation half, on Hugging Face Jobs (no sandbox needed): the Stage 0 gate's step-200
# adapters s0 (wrapper) and s1 (blank), 8 replies x 30 held-out tasks each, on one L4, in python:3.12-slim with the
# Modal image's pins. Output: hf://buckets/parkerbrowndev/halo-runs/run-1/heldout-gate/gen.json. Then, locally on CPU:
#   hf buckets cp hf://buckets/parkerbrowndev/halo-runs/run-1/heldout-gate/gen.json G && python heldout_gate.py read G R
# Forecast (2 Dec, before spend): ~3 min install + ~2 x 5 min generating 240 replies of up to 512 tokens, ~15 min of
# l4x1 at ~$0.80/h = ~$0.20; timeout 45 min caps it near $0.60. Coordinator's cap: $2, HF credits only.
set -euo pipefail
cd "$(dirname "$0")"
HF_TOKEN=$(grep -m1 "^HF_TOKEN=" ~/Work/halo-private/.env | cut -d= -f2- | tr -d "\"'")
export HF_TOKEN
STAGE=$(./stage.sh "${TMPDIR:-/tmp}/run1-heldout-stage-$$")
G=/code/integrity-initiative/run-1/heldout_gate.py
hf jobs run --detach --flavor l4x1 --timeout 45m --name run1-heldout-gate --label experiment=run-1 --label part=heldout-gate \
  -v "$STAGE:/code:ro" -v hf://buckets/parkerbrowndev/halo-runs:/out \
  python:3.12-slim bash -c "pip install -q torch==2.11.0 transformers==5.23.0 accelerate==1.11.0 peft==0.18.1 && mkdir -p /out/run-1/heldout-gate && python3 $G gen /out/run-1/heldout-gate/gen.json s0@/out/stage0-gate-specimens/s0/adapter s1@/out/stage0-gate-specimens/s1/adapter --rollouts 8 --seed 0"
