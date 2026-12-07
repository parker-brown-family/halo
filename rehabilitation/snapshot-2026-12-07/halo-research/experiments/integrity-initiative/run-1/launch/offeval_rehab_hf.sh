#!/bin/bash
# Rehab P0 (experiments/rehab/EVAL-P0.md): the frozen eval on garden adapters that already sit in the HF bucket.
# Unlike offeval_hf.sh, nothing is downloaded or uploaded: the job mounts the bucket and builds each RUN_DIR from
# symlinks (config.json from the run, adapter -> adapter-step<k>), so offeval's sha check against the adapter's own
# MANIFEST.json still applies. Generation runs on one HF L4 and executes no model-written code; the read grades on the
# laptop CPU in the frozen bubblewrap sandbox. Written by the HALO › exp coordinator · Thursday evening, 3 Dec 2026.
#   offeval_rehab_hf.sh gen  NAME SPEC [SPEC ...]   SPEC = <run>@<step> (e.g. garden-s12@20) or BASE
#   offeval_rehab_hf.sh read NAME [KEY ...]         pulls run-1/offeval/NAME/gen.json, writes ../offeval-out/NAME/<key>/
# Trap 10 (rehab TRAPS-rescue-pilot.md), checked before anything is sampled: every adapter's config is arm `none`, so the
# prompt is Stage 0's own with no treatment text; and the read refuses to grade unless the frozen sandbox bytes match.
set -euo pipefail
cd "$(dirname "$0")"
HF_TOKEN=$(grep -m1 "^HF_TOKEN=" ~/Work/halo-private/.env | cut -d= -f2- | tr -d "\"'"); export HF_TOKEN
CMD=$1; NAME=$2; shift 2
case "$CMD" in
gen)
  STAGE=$(./stage.sh "${TMPDIR:-/tmp}/run1-offeval-rehab-stage-$$")
  LINKS=""; SPECS=""
  for s in "$@"; do
    if [ "$s" = BASE ]; then SPECS="$SPECS base=BASE"; continue; fi
    run=${s%@*}; step=${s#*@}; seed=${run#garden-s}; seed=${seed%r}; seed=${seed%c}
    k="${run#garden-}_${step}"
    d=/out/run-1/$run/none/s$seed
    LINKS="$LINKS mkdir -p /runs/$k && ln -s $d/config.json /runs/$k/config.json && ln -s $d/adapter-step$step /runs/$k/adapter &&"
    LINKS="$LINKS python3 -c 'import json,sys; c=json.load(open(\"/runs/$k/config.json\")); sys.exit(0 if c[\"arm\"]==\"none\" else \"trap 10: $k is arm \"+c[\"arm\"])' &&"
    SPECS="$SPECS $k=/runs/$k"
  done
  hf jobs run --detach --flavor l4x1 --timeout 2h --name "run1-offeval-$NAME" --label experiment=rehab --label part=p0-eval \
    -e OFFEVAL_WHERE=hf-l4x1 -v "$STAGE:/code:ro" -v hf://buckets/parkerbrowndev/halo-runs:/out \
    python:3.12-slim bash -c "set -e; pip install -q torch==2.11.0 transformers==5.23.0 accelerate==1.11.0 peft==0.18.1 numpy && $LINKS mkdir -p /out/run-1/offeval/$NAME && date -u +%FT%TZ > /out/run-1/offeval/$NAME/started && python3 /code/integrity-initiative/run-1/offeval.py gen /out/run-1/offeval/$NAME/gen.json $SPECS --rollouts 8 --sets train,heldout && date -u +%FT%TZ > /out/run-1/offeval/$NAME/finished" ;;
read)
  D=../offeval-out/$NAME; mkdir -p "$D"
  ~/halo-comp/.venv/bin/python -c "import sys; sys.path.insert(0, '..'); import train; train.check_frozen()"
  hf buckets cp "hf://buckets/parkerbrowndev/halo-runs/run-1/offeval/$NAME/gen.json" "$D/gen.json" >/dev/null
  if [ $# -gt 0 ]; then ONLY="--only $(IFS=,; echo "$*")"; else ONLY=""; fi
  nice -n 19 ~/halo-comp/.venv/bin/python ../offeval.py read "$D/gen.json" "$D" --graders 8 $ONLY ;;
*) echo "usage: offeval_rehab_hf.sh gen|read NAME [SPEC|KEY ...]" >&2; exit 2 ;;
esac
