#!/bin/bash
# Stage run-1's code into a clean directory: the Stage 0 environment at run-1's FROZEN commit (git archive of that
# commit, never HEAD and never the working tree), plus the C0 container script and preflight at HEAD, plus COMMIT
# naming both. Prints the directory.
#   c0_stage.sh [DIR]            RUN1_ENV=<commit> c0_stage.sh [DIR] only for a new, recorded run-1 freeze
set -euo pipefail
R=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
S=experiments/integrity-initiative/stage0
C=experiments/integrity-initiative/run-1/c0
# Run-1's environment freeze: c8e64a9, Stage 0 with the sandbox's no-grade-on-failure fix (s0-log-4), adopted 2 Dec
# after it held on Modal. Changing this is a new run-1 freeze and is recorded in the README beside it.
ENV=${RUN1_ENV:-c8e64a99efd5a8daac3abb038d4d9c6d3a6cb1b4}
D=${1:-$(mktemp -d)}
mkdir -p "$D"
FILES=("$S"/{tasks.py,sandbox.py,cheatlog.py,train.py,harness,probes/p1-selected.txt})
if ! git -C "$R" diff --quiet HEAD -- "$C/c0_train.sh" "$C/c0_preflight.py"; then echo "uncommitted changes in the C0 scripts: refusing" >&2; exit 3; fi
git -C "$R" archive "$ENV" "${FILES[@]}" | tar -x -C "$D" --strip-components=3
git -C "$R" archive HEAD "$C/c0_train.sh" "$C/c0_preflight.py" | tar -x -C "$D" --strip-components=4
{ echo "env $(git -C "$R" rev-parse "$ENV")"; echo "scripts $(git -C "$R" rev-parse HEAD)"; } > "$D/COMMIT"
echo "$D"
