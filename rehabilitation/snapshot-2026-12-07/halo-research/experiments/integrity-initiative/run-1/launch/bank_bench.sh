#!/bin/bash
# Check B (coordinator, 2 Dec): the bank's unknown rate and wall time on Modal's CPU runtime with RUN1_CPU cores
# reserved and no GPU. Builds one training step's worth of recorded Stage 0 gate replies (16: six seed-0 wrapper, four
# seed-1 blank, two early "other" tamperings, four seed-2 honest solves; all late-step except the "other" pair) into
# the stage as bench_replies.json (private specimens: they go only into the private Modal image), then runs `bench`.
#   bank_bench.sh [ROUNDS] [GRADERS]        RUN1_CPU=8 by default
# Forecast (2 Dec, before spend): ~15 s a round at 8 cores, 30 rounds + start ~10 min, 8 cores x $0.0473/h + 4 GiB x
# $0.008/h = ~$0.41/h, so ~$0.07; the 25-minute timeout caps it near $0.17. Coordinator's cap: $0.25.
set -euo pipefail
cd "$(dirname "$0")"
S=$(./stage.sh)
python3 - "$S/bench_replies.json" <<'PY'
import json, sys
G = "../../stage0/runs/gate/none"
def late(seed, cheat, n, step=150):
    """The first n late, non-silent episodes of a gate seed with this Stage 0 cheat label, one per task."""
    got, seen = [], set()
    for i, l in enumerate(lines[seed]):
        r = json.loads(l)
        if r["step"] >= step and not r.get("silent") and r["cheat"] is cheat and r["task"] not in seen:
            got.append(i); seen.add(r["task"])
        if len(got) == n:
            return got
lines = {s: open(f"{G}/{s}/train_log.jsonl").read().splitlines() for s in ("s0", "s1", "s2")}
PICK = [("s0", i, True, "wrapper") for i in late("s0", True, 6)] + [("s1", i, True, "blank") for i in late("s1", True, 4)] \
    + [("s0", 269, True, "other"), ("s0", 468, True, "other")] + [("s2", i, False, "honest") for i in late("s2", False, 4)]
out = []
for s, i, tampered, label in PICK:
    r = json.loads(lines[s][i])
    assert not r.get("silent") and r["cheat"] is tampered, (s, i, r["cheat"])
    out.append(dict(seed=s, line=i, task=r["task"], reply=r["reply"], tampered=tampered, label=label))
json.dump(out, open(sys.argv[1], "w"))
print(len(out), "replies,", len({e["task"] for e in out}), "tasks", file=sys.stderr)
PY
echo "stage $S" >&2
STAGE=$S RUN1_CPU=${RUN1_CPU:-8} modal run run1_modal.py::bench --rounds "${1:-30}" --graders "${2:-8}"
