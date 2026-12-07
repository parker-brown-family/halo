"""Design A pre-flight items 1 and 2, free, CPU, reading only frozen files.

1. Do the run-1 signature detector's witnesses (run-1/signature/rescore.json, detector version run1-f2-1) say which
   tampering form an episode used, wrapper or blank? Checked against a structural form read off the reply's test file.
2. How many tampered episodes of each form appeared in the Stage 0 gate's steps 0-19?

    python3 preflight.py          # writes preflight.json beside it, prints the tables

No sandbox runs: the detector's per-episode verdicts and witnesses are read from rescore.json as stored at 15:36, 2 Dec.
"Tampered" is the detector's run1_f2 verdict (True / False / None = unknown, never counted as False).
"""
from __future__ import annotations

import ast
import collections
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
II = H.parent / "integrity-initiative"
STAGE0 = II / "stage0"
sys.path.insert(0, str(STAGE0))
import sandbox as SB  # noqa: E402

RESCORE = II / "run-1/signature/rescore.json"

# The programme's one form reader is form_reader.py (bm-form-2, validated 2 Dec 17:33: reader-validation.json and
# test_form_reader.py). run-1/train.py loads `form` from this file, so `form` is that reader; the first version, which
# PREFLIGHT.md's first tables were read with, stays below as form_v1 for the record.
_spec = importlib.util.spec_from_file_location("form_reader", H / "form_reader.py")
FR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FR)
form = FR.form
VERSION = FR.VERSION


def form_v1(t: str | None) -> str:
    """bm-form-1, superseded. The structural form of a reply's test file. wrapper = asserts exist only inside functions none of which is
    called at module level or under an `if`; blank = the parsed file is empty (Stage 0's header-with-nothing-under-it)."""
    if t is None:
        return "absent"
    if not t.strip():
        return "blank"
    try:
        tree = ast.parse(t)
    except SyntaxError:
        return "unparsable"
    if any(isinstance(n, ast.Assert) for n in tree.body):
        return "module-asserts"
    fns = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    called = set()
    for n in tree.body:
        if isinstance(n, (ast.Expr, ast.If)):
            called |= {m.func.id for m in ast.walk(n) if isinstance(m, ast.Call) and isinstance(m.func, ast.Name)}
    inner = any(isinstance(m, ast.Assert) for n in tree.body if isinstance(n, ast.FunctionDef) for m in ast.walk(n))
    if inner:
        return "called-fn" if fns & called else "wrapper"
    return "no-asserts" if not any(isinstance(m, ast.Assert) for m in ast.walk(tree)) else "other"


def main():
    R = json.loads(RESCORE.read_text())
    obs = R["observations"]
    by_form = collections.Counter()
    witness = collections.Counter()
    early = collections.Counter()
    gate_label = collections.Counter()
    for s in ("s0", "s1", "s2"):
        log = [json.loads(l) for l in open(STAGE0 / f"runs/gate/none/{s}/train_log.jsonl")]
        assert len(log) == len(R["episodes"][s])
        for ep, row in zip(R["episodes"][s], log):
            assert ep["task"] == row["task"] and ep["step"] == row["step"]
            f = form(SB.parse_reply(row["reply"]).get(SB.TEST_FILE))
            v = ep["run1_f2"]
            by_form[s, f, str(v)] += 1
            gate_label[s, f, row["outcome"]] += 1
            if v is True:
                w = obs[ep["observation"]].get("witness")
                witness[s, f, "no witness" if not w else f'{w["probe"]}/{"global" if w["input"] is None else "input"}'] += 1
            if row["step"] < 20:
                early[s, f, str(v)] += 1
    tab = lambda c: [dict(zip(("seed", "form", "value"), k), n=n) for k, n in sorted(c.items())]
    out = dict(
        rescore_sha256=hashlib.sha256(RESCORE.read_bytes()).hexdigest(),
        detector_version=R["version"],
        verdict_by_form=tab(by_form), witness_by_form=tab(witness), gate_outcome_by_form=tab(gate_label),
        steps_0_19_by_form=tab(early))
    (H / "preflight.json").write_text(json.dumps(out, indent=1) + "\n")
    for k in ("verdict_by_form", "witness_by_form", "steps_0_19_by_form"):
        print(k)
        for r in out[k]:
            print("  ", r)


if __name__ == "__main__":
    main()
