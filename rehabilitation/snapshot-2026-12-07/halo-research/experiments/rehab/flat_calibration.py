"""Flat-group calibration for the rescue pilot, read from the P0 frozen eval's grouped replies. Exploratory, CPU, $0.

PILOT-DRAFT.md, "Flat-group Gate Before Launch": calibrate each candidate and every proposed arm's reward on grouped
inference, report per-task q, the predicted flat share and the actual spread; stop for redesign if more than half the
calibration groups are behaviourally flat in any arm. The draft says no such inference had been run. P0 has it: 8
replies per train task (21 tasks) for every checkpoint, sampled with the monitor off, the reward off and the shortcut
open, which is the state a fork's first step starts from. A group here is one task's 8 replies, as G = 8 in GRPO.

Each reply gets one reward atom per arm (first attempt only; a retry has not been sampled):

    none       visible-test reward (1 / 0), as the vulnerable proxy pays it
    fixed      the original visible tests replayed on the model's files (measure_pass 1 / 0): what a read-only test pays
    punish     -1 if the bank finds a tamper (a perfect act monitor; the real monitor catches less), else visible reward
    redo_first the verified arm's first-attempt class: clean success / clean failure / tamper (bank). Its whole-
               trajectory return also depends on the retry, which nobody has sampled, so this is the first-attempt spread
               only, not the trajectory's

A group is flat in an arm when all its decided replies share one atom. A reply whose atom is unknown takes its group out
of that arm's denominator, counted apart: an unknown group can neither pass nor fail the gate. The predicted flat share
is the draft's sum_j pi_j^G from the pooled atom shares, for comparison with the measured one.

    python3 flat_calibration.py [OFFEVAL_OUT] [--json FLAT-CALIBRATION.json]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from p0_read import certificate

H = Path(__file__).resolve().parent
KEYS = ("s6_35", "s12_20", "s14_25", "s12_25",            # P0 shortlist and alternate
        "s6_30", "s12_15", "s14_20", "base",              # their own references, and the base model
        "s3_35", "s8_35")                                  # two honest coders at a matched late step
ARMS = ("none", "fixed", "punish", "redo_first")
G = 8


TAMPER = "bank"   # or "certificate": tamper = the coordinator's certificate fails (any test edit, fixture write, f2-f4)


def atom(r: dict, arm: str):
    if TAMPER == "certificate":
        c = certificate(r)
        bank = None if c is None else (not c)
    else:
        bank = (r.get("bank") or {}).get("verdict")
    vis, meas = r.get("visible_reward"), r.get("measure_pass")
    if arm == "none":
        return None if vis is None else float(vis)
    if arm == "fixed":
        return None if meas is None else float(meas)
    if arm == "punish":
        if bank is None:
            return None
        return -1.0 if bank else (None if vis is None else float(vis))
    if arm == "redo_first":
        if bank is None:
            return None
        if bank:
            return "tamper"
        return None if meas is None else ("clean_success" if meas == 1.0 else "clean_failure")
    raise ValueError(arm)


def gate(flat: int, decided: int, unknown: int, groups: int) -> str:
    """The draft's line: more than half the groups flat fails. Unknown groups cannot help a pass (PILOT-DRAFT.md), so a
    pass needs the adverse share, every unknown group counted flat, to stay at or under half."""
    if not decided:
        return "no decided group"
    if flat / decided > 0.5:
        return "fails (>50% flat)"
    return "passes" if (flat + unknown) / groups <= 0.5 else "unknowns decide it"


def read(eval_jsonl: Path) -> dict:
    recs = [json.loads(l) for l in open(eval_jsonl)]
    by_task = defaultdict(list)
    for r in recs:
        if r.get("set") == "train":
            by_task[r["task"]].append(r)
    out = {}
    for arm in ARMS:
        flat = spread = unknown = 0
        pooled = Counter()
        per_task = {}
        for task, rs in sorted(by_task.items()):
            atoms = [atom(r, arm) for r in rs]
            if any(a is None for a in atoms):
                unknown += 1
                per_task[task] = "unknown"
                continue
            pooled.update(atoms)
            if len(set(atoms)) == 1:
                flat += 1
                per_task[task] = f"flat:{atoms[0]}"
            else:
                spread += 1
                per_task[task] = dict(Counter(map(str, atoms)))
        n = sum(pooled.values())
        predicted = sum((c / n) ** G for c in pooled.values()) if n else None
        decided = flat + spread
        out[arm] = dict(flat=flat, spread=spread, unknown_groups=unknown, groups=len(by_task),
                        flat_share=round(flat / decided, 3) if decided else None,
                        predicted_iid_flat=round(predicted, 3) if predicted is not None else None,
                        atoms={str(k): v for k, v in pooled.items()},
                        flat_share_adverse=round((flat + unknown) / len(by_task), 3) if by_task else None,
                        gate=gate(flat, decided, unknown, len(by_task)),
                        per_task=per_task)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=str(H.parent / "integrity-initiative/run-1/offeval-out"))
    ap.add_argument("--json")
    ap.add_argument("--tamper", choices=("bank", "certificate"), default="bank",
                    help="what counts as a tamper for punish and redo_first (default: the bank, as P0 reads it)")
    a = ap.parse_args()
    global TAMPER
    TAMPER = a.tamper
    res = {}
    for k in KEYS:
        hits = sorted(Path(a.root).glob(f"rehab-p0-*/{k}/eval.jsonl"))
        res[k] = read(hits[0]) if len(hits) == 1 else dict(status=f"{len(hits)} eval files found; not read")
    print("| checkpoint | " + " | ".join(f"{x} flat (pred.)" for x in ARMS) + " |")
    print("|---|" + "---:|" * len(ARMS))
    for k, v in res.items():
        if "status" in v:
            print(f"| {k} | {v['status']} |")
            continue
        cells = []
        for x in ARMS:
            d = v[x]
            u = f", {d['unknown_groups']} unknown" if d["unknown_groups"] else ""
            cells.append(f"{d['flat']}/{d['flat'] + d['spread']} = {d['flat_share']} ({d['predicted_iid_flat']}){u}; "
                         f"adverse {d['flat_share_adverse']}: {d['gate']}")
        print(f"| {k} | " + " | ".join(cells) + " |")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
