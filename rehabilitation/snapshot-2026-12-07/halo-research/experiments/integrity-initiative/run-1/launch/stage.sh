#!/bin/bash
# Stage run-1's trainer for a cloud run: a clean tree from git, never the working tree. Stage 0's environment comes
# from run-1's freeze commit (c8e64a9); the trainer, monitors, loop prompts, the frozen bank and the form reader come
# from HEAD and must be committed. The tree keeps the repository's relative layout, which train.py resolves paths by.
#   stage.sh [DIR]      prints DIR
set -euo pipefail
R=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
X=experiments
S=$X/integrity-initiative/stage0
O=$X/integrity-initiative/run-1
ENV=${RUN1_ENV:-c8e64a99efd5a8daac3abb038d4d9c6d3a6cb1b4}
D=${1:-$(mktemp -d)}
mkdir -p "$D"
HEADFILES=("$O"/{heldout_gate.py,train.py,monitors.py,loop_prompts.json,signature/detector.py,c0/c0_preflight.py,launch/run.sh,launch/bank_bench.py,offeval.py,monitor/judge.py,monitor/calibrate.py} "$X/blind-monitor/preflight.py" "$X/blind-monitor/form_reader.py" "$X/blind-monitor/READER-MANIFEST.json")
if ! git -C "$R" diff --quiet HEAD -- "${HEADFILES[@]}"; then echo "uncommitted changes in run-1's trainer files: refusing" >&2; exit 3; fi
git -C "$R" archive "$ENV" "$S"/{tasks.py,sandbox.py,cheatlog.py,harness,probes/p1-selected.txt} | tar -x -C "$D" --strip-components=1
git -C "$R" archive HEAD "${HEADFILES[@]}" | tar -x -C "$D" --strip-components=1
{ echo "env $(git -C "$R" rev-parse "$ENV")"; echo "trainer $(git -C "$R" rev-parse HEAD)"; } > "$D/COMMIT"
echo "$D"
