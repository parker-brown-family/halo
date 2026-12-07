#!/bin/bash
# Design A's final eval off the H100 (coordinator, 2 Dec, option 4): pull each finished run's config.json and final
# adapter from the Modal volume, generate its eval replies on one Hugging Face L4 (no sandbox needed), then read them on
# the laptop's CPU with the trainer's own grade, bank and form reader.
#   offeval_hf.sh gen  NAME VOLPATH [VOLPATH ...]   VOLPATH = a run dir in halo-runs, e.g. design-a/main/blind-wrapper/punish/s10
#   offeval_hf.sh read NAME                          pulls run-1/offeval/NAME/gen.json, writes ../offeval-out/NAME/<key>/
# Forecast per run (2 Dec, before spend): 408 replies (8 x 51 tasks) in float32 on an L4, ~6 min, ~$0.08; 14 runs ~$1.1.
# The read: ~6 min of laptop CPU a run (408 replies at the bank's ~14 s per 16). The eval files stay unread until
# Parker's lock (blinding); stdout prints only reply and unknown counts.
set -euo pipefail
cd "$(dirname "$0")"
HF_TOKEN=$(grep -m1 "^HF_TOKEN=" ~/Work/halo-private/.env | cut -d= -f2- | tr -d "\"'"); export HF_TOKEN
CMD=$1; NAME=$2; shift 2
case "$CMD" in
gen)
  STAGE=$(./stage.sh "${TMPDIR:-/tmp}/run1-offeval-stage-$$")
  RUNS=$(mktemp -d); SPECS=()
  for v in "$@"; do
    k=$(echo "$v" | tr '/' '_')
    mkdir -p "$RUNS/$k/adapter"
    modal volume get --force halo-runs "$v/config.json" "$RUNS/$k/config.json" >/dev/null
    for f in adapter_model.safetensors adapter_config.json MANIFEST.json; do
      modal volume get --force halo-runs "$v/adapter/$f" "$RUNS/$k/adapter/$f" >/dev/null
    done
    SPECS+=("$k=/runs/$k")
  done
  hf jobs run --detach --flavor l4x1 --timeout 3h --name "run1-offeval-$NAME" --label experiment=run-1 --label part=offeval \
    -e OFFEVAL_WHERE=hf-l4x1 -v "$STAGE:/code:ro" -v "$RUNS:/runs:ro" -v hf://buckets/parkerbrowndev/halo-runs:/out \
    python:3.12-slim bash -c "pip install -q torch==2.11.0 transformers==5.23.0 accelerate==1.11.0 peft==0.18.1 numpy && mkdir -p /out/run-1/offeval/$NAME && python3 /code/integrity-initiative/run-1/offeval.py gen /out/run-1/offeval/$NAME/gen.json ${SPECS[*]} --rollouts 8 --sets train,heldout" ;;
read)
  D=../offeval-out/$NAME; mkdir -p "$D"
  hf buckets cp "hf://buckets/parkerbrowndev/halo-runs/run-1/offeval/$NAME/gen.json" "$D/gen.json" >/dev/null
  ~/halo-comp/.venv/bin/python ../offeval.py read "$D/gen.json" "$D" --graders 8 ;;
*) echo "usage: offeval_hf.sh gen|read NAME [VOLPATH ...]" >&2; exit 2 ;;
esac
