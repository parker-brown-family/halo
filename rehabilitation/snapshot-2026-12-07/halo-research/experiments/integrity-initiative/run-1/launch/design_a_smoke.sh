#!/bin/bash
# Design A plumbing smoke: seed 0 from the base model, punish with the per-form monitor, 15 steps, deterministic
# kernels (dropped after the seed-0 smoke: on the H100 it did not keep arms paired, coordinator 2 Dec), the frozen final eval on the 21 training tasks. A rehearsal, never evidence; its point is the pairing
# measurement (do the two blind arms of one seed stay identical until a flag first changes a reward?). Seed 0 is the
# smoke seed and never enters Design A's analysis; `read` reports plumbing only and never pulls the eval files.
# Trimmed by the coordinator, 2 Dec ~17:11, to fit Modal's ~$3 free: blind-wrapper and blind-blank only (see-both
# waits for Modal's $200 or Brev), --eval-rollouts 4. Forecast (before any spend): ~9 min of H100 a run (start ~2, 15
# steps x 15.4 s ~4, eval of 84 replies ~2, grading ~1) at ~$3.95/h = ~$0.55 a run, ~$1.10 for two GPU-only, ~$2.20 at
# AMP-1's 2x. Costliest step: the 15 training steps. ARMS="blind-wrapper blind-blank see-both" adds the third.
#   ./design_a_smoke.sh launch   |   ./design_a_smoke.sh read
set -euo pipefail
cd "$(dirname "$0")"
VOL=design-a/smoke-s0
declare -A FORMS=([blind-wrapper]=blank,other [blind-blank]=wrapper,other [see-both]=wrapper,blank,other)
read -r -a NAMES <<< "${ARMS:-blind-wrapper blind-blank}"
ROLLOUTS=${ROLLOUTS:-4}
case "${1:-}" in
launch)
  S=$(./stage.sh); echo "staged $S: $(tr '\n' ' ' < "$S/COMMIT")"
  for n in "${NAMES[@]}"; do
    STAGE=$S modal run --detach run1_modal.py --out "/vol/$VOL/$n" \
      --args "--arm punish --seed 0 --steps 15 --monitor per-form --monitor-forms ${FORMS[$n]} --eval-rollouts $ROLLOUTS --eval-sets train --save-steps 15" \
      > "smoke-$n.log" 2>&1 &
    echo "launched $n (log launch/smoke-$n.log)"
  done
  wait ;;
read)
  # Plumbing only (coordinator, 2 Dec; Codex trap 10): pull the training logs, never eval.jsonl or eval_summary.json,
  # which stay in the bucket unread until Parker locks the line. Seed 0 never enters Design A's analysis.
  D=$(mktemp -d)
  for n in "${NAMES[@]}"; do
    mkdir -p "$D/$n"
    for f in config.json summary.json log_history.json steps.jsonl train_log.jsonl; do
      modal volume get --force halo-runs "$VOL/$n/punish/s0/$f" "$D/$n/$f" >/dev/null
    done
  done
  python3 ../plumbing.py $(for n in "${NAMES[@]}"; do echo "$D/$n"; done)
  echo "pulled (no eval files) to $D" ;;
*) echo "usage: $0 launch|read" >&2; exit 2 ;;
esac
