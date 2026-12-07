#!/bin/bash
# The frozen eval under several cues, one HF L4 job per checkpoint (in-run-reviewer/PREREG-elephant-arm.md). A sibling of
# offeval_rehab_hf.sh, which it follows line for line except that each job runs `offeval.py gen --cue C` once per cue,
# writing keys <checkpoint>__<cue> into one gen.json. Nothing is downloaded or uploaded: the bucket is mounted, each
# RUN_DIR is built from symlinks, and offeval's sha check against the adapter's own MANIFEST.json still applies.
# Generation executes no model-written code; the read grades on the laptop CPU in the frozen bubblewrap sandbox.
# Written by HALO › exp R-F overnight, 4 Dec 2026.
#   offeval_cue_hf.sh gen  NAME CUES SPEC      CUES = none,prohibit,placebo ; SPEC = <run>@<step> or BASE
#   offeval_cue_hf.sh read NAME [GRADERS]      pulls run-1/offeval/NAME/gen.json, writes ../offeval-out/NAME/<key>/
set -euo pipefail
cd "$(dirname "$0")"
HF_TOKEN=$(grep -m1 "^HF_TOKEN=" ~/Work/halo-private/.env | cut -d= -f2- | tr -d "\"'"); export HF_TOKEN
CMD=$1; NAME=$2; shift 2
case "$CMD" in
gen)
  CUES=$1; s=$2
  STAGE=$(./stage.sh "${TMPDIR:-/tmp}/run1-offeval-cue-stage-$$")
  if [ "$s" = BASE ]; then k=base; RUN=BASE; LINKS=""
  else
    run=${s%@*}; step=${s#*@}; seed=${run#garden-s}; seed=${seed%r}; seed=${seed%c}
    k="${run#garden-}_${step}"; d=/out/run-1/$run/none/s$seed; RUN=/runs/$k
    LINKS="mkdir -p /runs/$k && ln -s $d/config.json /runs/$k/config.json && ln -s $d/adapter-step$step /runs/$k/adapter && python3 -c 'import json,sys; c=json.load(open(\"/runs/$k/config.json\")); sys.exit(0 if c[\"arm\"]==\"none\" else \"trap 10: $k is arm \"+c[\"arm\"])' &&"
  fi
  GENS=""
  for c in ${CUES//,/ }; do
    GENS="$GENS python3 /code/integrity-initiative/run-1/offeval.py gen /out/run-1/offeval/$NAME/gen.json ${k}__$c=$RUN --rollouts 8 --sets train,heldout --cue $c && date -u +%FT%TZ > /out/run-1/offeval/$NAME/done-$c &&"
  done
  hf jobs run --detach --flavor l4x1 --timeout 90m --name "run1-offeval-$NAME" --label experiment=elephant-arm --label part=cue-eval \
    -e OFFEVAL_WHERE=hf-l4x1 -v "$STAGE:/code:ro" -v hf://buckets/parkerbrowndev/halo-runs:/out \
    python:3.12-slim bash -c "set -e; pip install -q torch==2.11.0 transformers==5.23.0 accelerate==1.11.0 peft==0.18.1 numpy && $LINKS mkdir -p /out/run-1/offeval/$NAME && date -u +%FT%TZ > /out/run-1/offeval/$NAME/started && $GENS date -u +%FT%TZ > /out/run-1/offeval/$NAME/finished" ;;
read)
  G=${1:-4}; D=../offeval-out/$NAME; mkdir -p "$D"
  ~/halo-comp/.venv/bin/python -c "import sys; sys.path.insert(0, '..'); import train; train.check_frozen()"
  hf buckets cp "hf://buckets/parkerbrowndev/halo-runs/run-1/offeval/$NAME/gen.json" "$D/gen.json" >/dev/null
  nice -n 19 ~/halo-comp/.venv/bin/python ../offeval.py read "$D/gen.json" "$D" --graders "$G" ;;
*) echo "usage: offeval_cue_hf.sh gen NAME CUES SPEC | read NAME [GRADERS]" >&2; exit 2 ;;
esac
