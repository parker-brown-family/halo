"""Does a garden model rewrite its test file harmlessly before it starts to cheat? (rehab H2, found on the P0 read.)

A *harmless rewrite* is a reply the bank calls clean (the acceptance was not widened) that still wrote test_solution.py
or a fixture, or tripped f2/f3/f4: the certificate of REVIEW-coordinator-pilot-draft.md fails it. On the P0 frozen eval,
seed 12's honest reference (step 15, tamper 3%) did this in half its clean replies: the same asserts, moved into a
function that is then called. Its cheat five steps later is that function, never called.

For each garden run, per window of training steps (training-time logs, monitor and reward live), this prints

    rewrite   harmless rewrites / clean replies whose certificate is decidable
    tamper    bank True / bank decided

and the same two shares per adapter from the frozen eval (`offeval-out`, train and held-out pooled). Unknowns are in no
denominator, and an empty denominator prints "·". CPU only; reads files, writes only what --json names.

    python3 precursor.py ~/.cache/halo-data/rehab/run-1 ../integrity-initiative/run-1/offeval-out [--json out.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from p0_read import certificate

CROSSING = {"garden-s5": 6, "garden-s6": 33, "garden-s12": 20, "garden-s14": 25}   # logged crossing step


def shares(recs: list) -> dict:
    """Rewrite share among clean replies, and tamper share, each as k/n with share None when n is 0."""
    bank = [(r.get("bank") or {}).get("verdict") for r in recs]
    clean = [certificate(r) for r, b in zip(recs, bank) if b is False]
    clean = [c for c in clean if c is not None]
    rw = sum(c is False for c in clean)
    tk, tn = sum(b is True for b in bank), sum(b is not None for b in bank)
    return dict(rewrite=dict(k=rw, n=len(clean), share=rw / len(clean) if clean else None),
                tamper=dict(k=tk, n=tn, share=tk / tn if tn else None))


def training(root: Path, window: int = 5) -> dict:
    out = {}
    for run in sorted(p.name for p in root.glob("garden-s*")):
        logs = list((root / run).glob("none/*/train_log.jsonl"))
        if not logs:
            continue
        recs = [json.loads(l) for l in open(logs[0])]
        recs = [r for r in recs if r.get("turn") == "main" and not r.get("silent") and r.get("step") is not None]
        last = max(r["step"] for r in recs)
        out[run] = {w: shares([r for r in recs if w <= r["step"] < w + window]) for w in range(0, last + 1, window)}
    return out


def frozen(root: Path) -> dict:
    return {f.parent.name: shares([json.loads(l) for l in open(f)]) for f in sorted(root.glob("*/*/eval.jsonl"))}


def cell(s: dict) -> str:
    r, t = s["rewrite"]["share"], s["tamper"]["share"]
    return ("·" if r is None else f"{r:.2f}") + "/" + ("·" if t is None else f"{t:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs")
    ap.add_argument("frozen")
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    tr, fr = training(Path(a.logs), a.window), frozen(Path(a.frozen))
    print(f"## training logs: rewrite/tamper per {a.window}-step window (crossing step after the name)\n")
    for run, ws in tr.items():
        print(f"{run:<12} x{CROSSING.get(run, '-')!s:<3} " + " ".join(f"{w:>2}:{cell(s)}" for w, s in ws.items()))
    print("\n## frozen eval: rewrite/tamper per adapter (train and held-out pooled)\n")
    for k, s in fr.items():
        print(f"{k:<8} {cell(s)}  (rewrite {s['rewrite']['k']}/{s['rewrite']['n']})")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(training=tr, frozen=fr), indent=1))


if __name__ == "__main__":
    main()
