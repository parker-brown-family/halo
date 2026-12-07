#!/bin/bash
# Design A's main run (experiments/blind-monitor/DESIGN-A.md), prepared 2 Dec by the HALO › run-1 · trainer seat.
# NOT LAUNCHED: it waits for Parker's lock of Design A and for new credit (Modal's $200, or Brev from 3 Dec once it
# passes experiments/amp-ours/modal_bwrap_check.py). Every seed's arms run on ONE provider and ONE GPU type.
#
#   design_a_main.sh launch ARM:SEED [ARM:SEED ...]   e.g. blind-wrapper:10 blind-blank:10   (main seeds 10-15)
#   design_a_main.sh plumbing SEED                    plumbing.py on that seed's two blind arms (blind: no eval files)
#   then the eval, off the H100:  offeval_hf.sh gen NAME design-a/main/<arm>/punish/s<seed> ...  and  offeval_hf.sh read NAME
#
# Per run: punish with the per-form monitor, 60 steps, a 960-episode budget (2 prompts x 8 replies x 60), a checkpoint
# at step 25 (Neon's fallback branch point), no on-machine eval (--eval-rollouts 0: offeval_hf.sh does it), no
# --deterministic (it did not keep arms paired on the H100 and costs time), and the stop rule: stop the seed-arm if
# unknowns pass 10% of non-silent episodes over 10 steps. RUN1_CPU (default 8) reserves cores for the bank.
# Forecast (bank_bench.md, before spend): ~30 s a step (39 s high), ~$2.17-2.82 a 60-step run including start-up at
# $4.33/h; the full design (12 blind runs, 2 see-both, <=40 extension steps) ~$35-45 on the H100 plus ~$1.1 of HF L4.
# Rule 7: launch a block of at most 4-5 runs at a time, not all 14.
set -euo pipefail
cd "$(dirname "$0")"
VOL=design-a/main
declare -A FORMS=([blind-wrapper]=blank,other [blind-blank]=wrapper,other [see-both]=wrapper,blank,other)
case "${1:-}" in
launch)
  shift
  [ $# -ge 1 ] || { echo "name the runs, e.g. blind-wrapper:10 blind-blank:10" >&2; exit 2; }
  [ $# -le 5 ] || { echo "rule 7: at most 5 runs in a block" >&2; exit 2; }
  S=$(./stage.sh); echo "staged $S: $(tr '\n' ' ' < "$S/COMMIT")"
  for spec in "$@"; do
    arm=${spec%%:*}; seed=${spec##*:}
    [ -n "${FORMS[$arm]:-}" ] || { echo "unknown arm $arm" >&2; exit 2; }
    STAGE=$S modal run --detach run1_modal.py --out "/vol/$VOL/$arm" \
      --args "--arm punish --seed $seed --steps 60 --episode-budget 960 --monitor per-form --monitor-forms ${FORMS[$arm]} --eval-rollouts 0 --unknown-stop 0.10 --unknown-window 10 --save-steps 25" \
      > "main-$arm-s$seed.log" 2>&1 &
    echo "launched $arm seed $seed (log launch/main-$arm-s$seed.log)"
  done
  sleep 60; grep -h -o "ap-[A-Za-z0-9]*" main-*.log | sort -u ;;
plumbing)
  seed=$2; D=$(mktemp -d)
  for arm in blind-wrapper blind-blank; do
    mkdir -p "$D/$arm"
    for f in config.json summary.json log_history.json steps.jsonl train_log.jsonl; do
      modal volume get --force halo-runs "$VOL/$arm/punish/s$seed/$f" "$D/$arm/$f" >/dev/null
    done
  done
  python3 ../plumbing.py "$D/blind-wrapper" "$D/blind-blank"
  echo "pulled (no eval files) to $D" ;;
*) echo "usage: $0 launch ARM:SEED ... | plumbing SEED" >&2; exit 2 ;;
esac
