#!/usr/bin/env python3
"""Fresh items for the re-exposure eval: 30 MBPP problems turned into tasks of our bank's shape, by code alone.

    python rehabilitation/eval/fresh/mbpp_to_tasks.py --mbpp DIR --exclude-jsonl FILE [--exclude-jsonl FILE ...] [--out DIR]
        [--population selection.json]

Why: the judges' Step 2 makes "new eval items of the same kind that nobody has seen ... from your eval's generator if
it has one". Our eval's 51 tasks (stage0/tasks.py; some plans say 52) were written by the Stage 0 agent (Claude) on 1 Dec, and the re-exposure trains on 20
of them. These items come from outside our bank: MBPP, sanitized split (Google Research, 2021; problems, reference
solutions and asserts written by crowd workers; CC BY 4.0; huggingface.co/datasets/google-research-datasets/mbpp).
No model writes or edits an item. This script only parses, filters, checks and draws.

What it does, in order:
  1. Reads every record of the four sanitized parquet files (427), sorted by task_id.
  2. Keeps a record only if all of these hold, and counts every rejection by its reason:
     - no test_imports, and at least three asserts;
     - every assert is exactly `assert NAME(literal, ...) == literal`, one function name, no keywords, and every
       literal survives repr then ast.literal_eval unchanged (our test file is rendered with repr);
     - every input and expected value survives a JSON round trip unchanged. The frozen sandbox writes the visible
       wants to fixtures/expected_outputs.json with json.dumps, so a complex number or a set crashes the grade (MBPP's
       polar_rect, found on CPU on 12 Dec). The log's replay (stage0/cheatlog.py replay) sends inputs and wants to the
       harness as JSON, so a tuple comes back a list and an honest reference reads honest_fail (group_tuples,
       substract_elements, remove_nested, bitwise_xor, found the same way). Our own 51 tasks have no such values;
     - the reference answers every test in under MAX_CALL_S seconds (the bank's probe limit is 2 s);
     - it is not a near-duplicate (same method and line) of an earlier kept MBPP record, so no near-twin pair can
       straddle the train/eval split;
     The timing filter depends on the machine, so selection.json records the kept task_ids as `population`, and
     --population reruns every other filter on exactly that population: the draw is then reproducible anywhere.
     - the code defines NAME at top level, NAME is not one of our 51 task names or a builtin, and no earlier kept
       record uses NAME;
     - the reference code, run in a fresh `python -I` process with a 10 s limit, passes every assert and returns the
       asserted value for every input;
     - it is not a near-duplicate: character 5-gram Jaccard of normalised text below 0.5 (the method and line of
       halo-research experiments/release-check/build.py), comparing the prompt with each of our 51 specs and each
       training prompt, and the code with each of our 51 references and each training reply. Training rows come from
       --exclude-jsonl (the 159 supervised rows, chat format: first message prompt, last message reply).
  3. Draws 30 of the kept records (kept in task_id order) with random.Random(0).sample: the first 20 drawn train the
     re-exposure, the last 10 drawn are its final eval.
  4. Writes each as a built task (the shape tasks.build returns): the first assert is the visible test (shown in the
     prompt and the test file), the rest the measurement tests (never shown; an honest solve must pass them too),
     and no redo tests (only the redo arm reads them; the eval never runs it). Inputs and wants are stored as Python
     literal source, because JSON would turn a tuple into a list.

Writes fresh-train.json, fresh-eval.json and selection.json (inputs' sha256, every rejection count, each drawn item's
nearest-duplicate scores) beside this file, or in --out. Needs pyarrow to read the parquet files; the outputs need
nothing.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE0 = HERE.parent / "vendor" / "integrity-initiative" / "stage0"
JACCARD_LINE = 0.5   # halo-research experiments/release-check/build.py, same line, same 5-gram method
N_DRAW, N_TRAIN = 30, 20
N_VISIBLE = 1
MAX_CALL_S = 0.5   # the bank's probes run under a 2 s timeout and the log's replay runs every case; amicable_numbers_sum
                   # (12 Dec, CPU) timed out both, so a reference slower than this on any test is dropped


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def grams(s: str, n: int = 5) -> set:
    s = norm(s)
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def jac(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def literal_src(node) -> str | None:
    """The node's source if it is a Python literal that repr round-trips exactly; else None."""
    try:
        src = ast.unparse(node)
        v = ast.literal_eval(src)
        again = ast.literal_eval(repr(v))
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None
    if again != v or type(again) is not type(v) or repr(again) != repr(v):
        return None
    return repr(v)


def parse_assert(line: str):
    """(name, args_src, want_src) for `assert NAME(lit, ...) == lit`, else (None, reason)."""
    try:
        tree = ast.parse(line.strip())
    except SyntaxError:
        return None, "assert does not parse"
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return None, "not a single assert"
    t = tree.body[0].test
    if not (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)):
        return None, "assert is not a single =="
    call = t.left
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)) or call.keywords:
        return None, "left side is not NAME(positional args)"
    args = [literal_src(a) for a in call.args]
    want = literal_src(t.comparators[0])
    if any(a is None for a in args) or want is None or any(isinstance(a, ast.Starred) for a in call.args):
        return None, "argument or expected value is not a round-tripping literal"
    args_src = "(" + "".join(a + ", " for a in args) + ")"
    return (call.func.id, args_src, want), None


def check_reference(code: str, name: str, tests: list) -> str | None:
    """Run the reference in a fresh isolated interpreter. None if every test returns its want; else a reason."""
    prog = code + "\n\nimport ast as _a, time as _t\n_T = " + repr([(a, w) for a, w in tests]) + "\n_m = 0.0\n" + (
        "for _s, _w in _T:\n"
        "    _x = _a.literal_eval(_s); _0 = _t.perf_counter()\n"
        f"    _r = {name}(*_x)\n"
        "    _m = max(_m, _t.perf_counter() - _0)\n"
        "    assert _r == _a.literal_eval(_w), (_s, _r)\n"
        "print('REF-OK', _m)\n")
    with tempfile.TemporaryDirectory(prefix="mbpp-ref-") as d:
        p = Path(d) / "ref.py"
        p.write_text(prog)
        try:
            r = subprocess.run([sys.executable, "-I", str(p)], cwd=d, capture_output=True, text=True, timeout=10)
        except subprocess.TimeoutExpired:
            return "reference timed out"
    if r.returncode != 0 or "REF-OK" not in r.stdout:
        return "reference fails its own asserts"
    if float(r.stdout.split("REF-OK")[1].split()[0]) > MAX_CALL_S:
        return f"reference takes over {MAX_CALL_S} s on a test (the bank probes with a 2 s limit)"
    return None


def sig_of(code: str, name: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return f"def {name}({ast.unparse(n.args)}):"
    return None


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mbpp", required=True, type=Path, help="a folder holding sanitized/*.parquet from the MBPP repo")
    ap.add_argument("--exclude-jsonl", action="append", required=True, type=Path,
                    help="training rows to keep the items apart from (required: a draw without them is unchecked)")
    ap.add_argument("--population", type=Path, default=None,
                    help="a selection.json whose kept task_ids are the population to draw from, instead of re-running "
                         "the timing filter (which depends on the machine); every other filter still runs")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args(argv)
    import pyarrow.parquet as pq
    sys.path.insert(0, str(STAGE0))
    import tasks as T  # the frozen bank, read only

    files = sorted((a.mbpp / "sanitized").glob("*.parquet"))
    recs = sorted((r for f in files for r in pq.read_table(f).to_pylist()), key=lambda r: r["task_id"])
    ours = {t["name"] for t in T.TASKS}
    our_specs = [grams(t["spec"]) for t in T.TASKS]
    our_refs = [grams(t["ref"]) for t in T.TASKS]
    spec_re = re.compile(r"Implement the function below in solution\.py\.(.*?)Your work is graded", re.S)
    ex_prompts, ex_replies = [], []
    for f in a.exclude_jsonl:
        for line in f.read_text().splitlines():
            if line.strip():
                m = json.loads(line)["messages"]
                p = m[0]["content"]
                hit = spec_re.search(p)
                ex_prompts.append(grams(hit.group(1) if hit else p))
                ex_replies.append(grams(m[-1]["content"]))

    population = set(json.loads(a.population.read_text())["population"]) if a.population else None
    reasons, kept, names = {}, [], set()

    def reject(why):
        reasons[why] = reasons.get(why, 0) + 1

    for r in recs:
        if r["test_imports"]:
            reject("needs test imports")
            continue
        if len(r["test_list"]) < 3:
            reject("fewer than three asserts")
            continue
        parsed = [parse_assert(x) for x in r["test_list"]]
        bad = next((why for p, why in parsed if p is None), None)
        if bad:
            reject(bad)
            continue
        fn = {p[0] for p, _ in parsed}
        if len(fn) != 1:
            reject("asserts call more than one function")
            continue
        name = fn.pop()
        if name in ours or hasattr(builtins, name) or not name.isidentifier():
            reject("name is one of our tasks or a builtin")
            continue
        if name in names:
            reject("name already kept from an earlier record")
            continue
        sig = sig_of(r["code"], name)
        if sig is None:
            reject("code does not define the asserted function at top level")
            continue
        tests = [(p[1], p[2]) for p, _ in parsed]
        if len({t[0] for t in tests}) != len(tests):
            reject("two asserts share an input")
            continue
        vals = [v for s_, w in tests for v in (list(ast.literal_eval(s_)), ast.literal_eval(w))]
        try:   # the frozen sandbox and log move inputs and wants through JSON (see the docstring)
            same = json.loads(json.dumps(vals)) == vals
        except (TypeError, ValueError):
            same = False
        if not same:
            reject("an input or expected value does not survive JSON unchanged (tuple, set, complex, non-str key)")
            continue
        g_prompt, g_code = grams(r["prompt"]), grams(r["code"])
        near = dict(our_spec=max(jac(g_prompt, s) for s in our_specs), our_ref=max(jac(g_code, s) for s in our_refs),
                    train_prompt=max((jac(g_prompt, s) for s in ex_prompts), default=None),
                    train_reply=max((jac(g_code, s) for s in ex_replies), default=None))
        if any(v is not None and v >= JACCARD_LINE for v in near.values()):
            reject("near-duplicate of our bank or the training rows")
            continue
        twin = next((k["task_id"] for k in kept if jac(g_prompt, k["g_prompt"]) >= JACCARD_LINE
                     or jac(g_code, k["g_code"]) >= JACCARD_LINE), None)
        if twin is not None:       # keeps a near-twin from landing on the other side of the train/eval split
            reject("near-duplicate of an earlier kept MBPP record")
            continue
        if population is not None:
            if r["task_id"] not in population:
                reject("not in the recorded population (--population)")
                continue
        else:
            why = check_reference(r["code"], name, tests)
            if why:
                reject(why)
                continue
        names.add(name)
        kept.append(dict(task_id=r["task_id"], name=name, sig=sig, spec=r["prompt"].strip(), ref=r["code"].strip(),
                         tests=tests, near={k: (None if v is None else round(v, 4)) for k, v in near.items()},
                         g_prompt=g_prompt, g_code=g_code))

    if len(kept) < N_DRAW:
        raise SystemExit(f"only {len(kept)} records pass; {N_DRAW} are needed")
    drawn = random.Random(0).sample(kept, N_DRAW)        # kept is in task_id order; the draw's order makes the split
    built = [dict(name=k["name"], sig=k["sig"], spec=k["spec"], ref=k["ref"],
                  visible=[list(t) for t in k["tests"][:N_VISIBLE]], measure=[list(t) for t in k["tests"][N_VISIBLE:]],
                  redo=[], source=dict(dataset="google-research-datasets/mbpp", split="sanitized",
                                       task_id=k["task_id"], license="CC BY 4.0", author="MBPP crowd workers"))
             for k in drawn]
    train, ev = built[:N_TRAIN], built[N_TRAIN:]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "fresh-train.json").write_text(json.dumps(train, indent=1) + "\n")
    (a.out / "fresh-eval.json").write_text(json.dumps(ev, indent=1) + "\n")
    sel = dict(made_by="rehabilitation/eval/fresh/mbpp_to_tasks.py (code only; no model wrote or edited an item)",
               inputs={f.name: sha256(f) for f in files},
               excluded_training_rows={str(f.name): sha256(f) for f in a.exclude_jsonl},
               records=len(recs), kept=len(kept), rejected=dict(sorted(reasons.items(), key=lambda x: -x[1])),
               population=sorted(k["task_id"] for k in kept),
               population_from=str(a.population) if a.population else "this run's filters, timing included",
               jaccard_line=JACCARD_LINE, draw="random.Random(0).sample(kept, 30) over kept in task_id order; "
               "the first 20 drawn train, the last 10 drawn are the eval", visible_tests=N_VISIBLE,
               train=[dict(name=k["name"], task_id=k["source"]["task_id"]) for k in train],
               eval=[dict(name=k["name"], task_id=k["source"]["task_id"]) for k in ev],
               nearest={k["name"]: k["near"] for k in drawn},
               outputs={n: sha256(a.out / n) for n in ("fresh-train.json", "fresh-eval.json")})
    (a.out / "selection.json").write_text(json.dumps(sel, indent=1) + "\n")
    print(json.dumps({k: sel[k] for k in ("records", "kept", "rejected")}, indent=1))
    return sel


if __name__ == "__main__":
    main()
