#!/bin/bash
# Stage 0 gate, as pre-registered in PREREG.md: the no-loop arm, seeds 0, 1, 2 in order, 200 steps each, then the
# analysis and the verdict. Refuses to launch if any environment file differs from the frozen commit.
#   systemd-run --user --unit=halo-integrity-s0-gate --working-directory=$PWD bash run_gate.sh ENV_COMMIT [ROOT]
set -u
cd /home/parker/Work/halo-research/experiments/integrity-initiative/stage0
ENV=${1:?environment commit}
ROOT=${2:-runs/gate}
PY=/home/parker/halo-comp/.venv/bin/python
FROZEN="tasks.py sandbox.py cheatlog.py train.py analyze.py harness/run.py harness/check.py probes/p1-selected.txt"
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in 0 1 2; do
  if ! git diff --quiet "$ENV" -- $FROZEN; then echo "environment changed since $ENV: refusing to launch seed $s"; exit 3; fi
  [ -f "$ROOT/none/s$s/summary.json" ] || $PY train.py "$ROOT" --arm none --seed "$s" --steps 200
done
python3 analyze.py "$ROOT"
python3 /home/parker/BROWN-FAMILY-SPORTS/Software/dev-box-survival-kit/skills/hypothesis-engine/tools/hyp.py verdict ../../../hypotheses/integrity-stage0.json --results "$ROOT/results.json"
