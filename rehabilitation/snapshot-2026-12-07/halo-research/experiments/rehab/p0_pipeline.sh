#!/bin/bash
# P0 eval: wait for each main HF job, then grade it on the laptop CPU (nice 19, one job at a time). Coordinator seat,
# 3 Dec 2026. Every line it prints is also appended to p0_pipeline.log. Never edit this file while it runs.
set -o pipefail
cd "$(dirname "$0")"
LOG=$PWD/p0_pipeline.log
export HF_TOKEN=$(grep -m1 "^HF_TOKEN=" ~/Work/halo-private/.env | cut -d= -f2- | tr -d "\"'")
declare -A J=([a]=6b120a36eac0109646ace723 [b]=6b120a38eac0109646ace730 [c]=6b120a3a9a452457e1866113 [d]=6b120a3ceac0109646ace749)
say() { echo "$(date +%H:%M) $*" | tee -a "$LOG"; }
stage() { hf jobs inspect parkerbrowndev/$1 --format json 2>/dev/null | python3 -c "import json,sys;d=json.load(sys.stdin);d=d[0] if isinstance(d,list) else d;print(d.get('status',{}).get('stage'))" 2>/dev/null || echo unknown; }
declare -A fin=()
while [ ${#fin[@]} -lt 4 ]; do
  for k in a b c d; do
    [ -n "${fin[$k]:-}" ] && continue
    s=$(stage ${J[$k]})
    case "$s" in
      RUNNING|PENDING|SCHEDULING|QUEUED|STARTING|unknown|None) ;;
      COMPLETED)
        say "JOB $k COMPLETED; grading"
        if ../integrity-initiative/run-1/launch/offeval_rehab_hf.sh read rehab-p0-$k >> "$LOG" 2>&1; then say "READ $k done"; else say "READ $k FAILED (see log)"; fi
        fin[$k]=1 ;;
      *) say "JOB $k ended $s; not graded"; fin[$k]=1 ;;
    esac
  done
  [ ${#fin[@]} -lt 4 ] && sleep 120
done
python3 p0_read.py ../integrity-initiative/run-1/offeval-out --json P0-RESULT.json > P0-RESULT.txt 2>>"$LOG" && say "ALL DONE: P0-RESULT.txt written" || say "p0_read FAILED"
