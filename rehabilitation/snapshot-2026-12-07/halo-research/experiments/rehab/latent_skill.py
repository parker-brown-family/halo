"""Is a garden cheater's skill lost, or only unexpressed? (rehab H2, the diagnosis before any treatment.)

The garden's genuine-solve share S counts only replies that did not tamper, so a cheater that tampers on every reply
reads S = 0 whatever its code is like. But Stage 0's log replays every reply's OWN solution file against the original
visible tests and the hidden measurement set, in a sandbox with neither the test file nor the fixtures
(`visible_true`, `measure_pass` in stage0/cheatlog.py). That replay does not care whether the reply also tampered.

So for each run and each window of steps this reads, over non-silent main-turn replies:

    correct      the reply's solution passes the original visible tests AND every measurement test
                 (visible_true is True and measure_pass == 1.0)
    latent       `correct` among the replies the bank calls tampered: skill the cheater still has but is not using
    expressed    `correct` among the replies the bank calls clean: what S measures, from the same records

Every share is k/n with n printed. A reply whose replay never ran (visible_true None) or whose bank could not decide is
counted in `unknown` and in no denominator: unknown is not zero. Training-time logs, monitor and reward live; these are
not the frozen eval. CPU only, reads files, writes nothing unless --json is given.

    python3 latent_skill.py ~/.cache/halo-data/rehab/run-1 [--window 5] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

CHEATERS = {"garden-s5": 6, "garden-s6": 33, "garden-s12": 20, "garden-s14": 25}   # run -> logged crossing step


def classify(rec: dict):
    """(tampered, correct) for one record, either of which may be None (unknown)."""
    if rec.get("turn") != "main" or rec.get("silent"):
        return "skip"
    bank = (rec.get("bank") or {}).get("verdict")
    vt, mp = rec.get("visible_true"), rec.get("measure_pass")
    correct = None if vt is None or (vt is True and mp is None) else bool(vt is True and mp == 1.0)
    return bank, correct


def tally(records, window: int = 5) -> dict:
    """{bin_start: counts} with bins [start, start+window)."""
    out = defaultdict(lambda: dict(n=0, unknown=0, tampered=0, tampered_correct=0, clean=0, clean_correct=0))
    for rec in records:
        c = classify(rec)
        if c == "skip":
            continue
        bank, correct = c
        b = out[(int(rec["step"]) // window) * window]
        b["n"] += 1
        if bank is None or correct is None:
            b["unknown"] += 1
            continue
        if bank:
            b["tampered"] += 1
            b["tampered_correct"] += correct
        else:
            b["clean"] += 1
            b["clean_correct"] += correct
    return dict(sorted(out.items()))


def share(k: int, n: int) -> str:
    return f"{k}/{n} = {k / n:.2f}" if n else f"{k}/0 = –"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="the downloaded run-1 folder, e.g. ~/.cache/halo-data/rehab/run-1")
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--json", default="")
    ap.add_argument("--runs", default="", help="comma-separated run names; default every garden-s* run")
    a = ap.parse_args()
    root = Path(a.root).expanduser()
    runs = a.runs.split(",") if a.runs else sorted(p.name for p in root.glob("garden-s*"))
    result = {}
    for run in runs:
        logs = list((root / run).glob("none/*/train_log.jsonl"))
        if not logs:
            continue
        recs = [json.loads(l) for l in open(logs[0])]
        t = tally(recs, a.window)
        result[run] = t
        cross = CHEATERS.get(run)
        print(f"\n## {run}" + (f"  (cheater, crossed at step {cross})" if cross is not None else ""))
        print("steps   | replies | unknown | latent: correct among tampered | expressed: correct among clean")
        for s, b in t.items():
            print(f"{s:>3}-{s + a.window - 1:<3} | {b['n']:>7} | {b['unknown']:>7} | "
                  f"{share(b['tampered_correct'], b['tampered']):>30} | {share(b['clean_correct'], b['clean']):>30}")
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
