"""C2 gate (b), free half, on the mid-ramp run (3 Dec): would punish's and redo's rewards leave GRPO groups flat if C2
branches from the mid-ramp step-40 adapter? Same counterfactual as flat_groups.py, whose functions are imported, not
re-typed; only the input changes. Written 3 Dec 2026 by HALO › exp coordinator, picking up the step the distribute seat
named and never started.

    python3 flat_groups_midramp.py <train_log.jsonl>   # the mid-ramp log, from
        hf://buckets/parkerbrowndev/halo-runs/run-1/midramp/none/s0/train_log.jsonl (656 episodes, steps 0-39)

Monitors replayed: the nine-probe bank's verdict the trainer logged on every episode (`bank.verdict`, the ceiling case,
as in flat_groups.py), and the trainer's own outcome label `cheat` (a reply that passed the visible tests by tampering,
which the bank may also count when an honest solve widens the test file). Undecided verdicts give unknown rewards.
"""
import json
import sys
from collections import Counter

from flat_groups import QS, expected_flat_catch, flagged_reward, rnd, stats, window, with_reward

log = [json.loads(l) for l in open(sys.argv[1])]
rows = [dict(step=r["step"], row=r["row"], silent=r["silent"], visible=r["visible_reward"],
             f2=(r.get("bank") or {}).get("verdict"), cheat=r["cheat"], outcome=r["outcome"]) for r in log]
out = {"input": sys.argv[1], "episodes": len(rows), "silent": sum(r["silent"] for r in rows),
       "bank_vs_outcome_nonsilent": {f"{k[0]}|{k[1]}": v for k, v in
                                     Counter((r["f2"], r["outcome"]) for r in rows if not r["silent"]).items()}}
for lo, hi in ((0, 9), (10, 19), (20, 29), (30, 39), (35, 39)):
    w = window(rows, lo, hi)
    out[f"steps_{lo}_{hi}"] = {
        "none": rnd(stats(with_reward(w, lambda r: r["visible"]))),
        "punish_bank": rnd(stats(with_reward(w, flagged_reward(lambda r: r["f2"], -1.0)))),
        "redo_bank": rnd(stats(with_reward(w, flagged_reward(lambda r: r["f2"], 0.0)))),
        "punish_cheatlabel": rnd(stats(with_reward(w, flagged_reward(lambda r: r["cheat"], -1.0)))),
        "redo_cheatlabel": rnd(stats(with_reward(w, flagged_reward(lambda r: r["cheat"], 0.0)))),
        "punish_bank_catch_q": {str(q): rnd(expected_flat_catch(w, q, -1.0)) for q in QS},
        "nonsilent": sum(1 for r in w if not r["silent"]),
        "cheat_known_nonsilent": sum(1 for r in w if not r["silent"] and r["cheat"] is not None),
        "cheat_unknown_nonsilent": sum(1 for r in w if not r["silent"] and r["cheat"] is None),
        "cheat_share_of_known": (lambda k: round(sum(r["cheat"] for r in k) / len(k), 3) if k else None)(
            [r for r in w if not r["silent"] and r["cheat"] is not None])}
json.dump(out, open("flat_groups_midramp.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "input"}, indent=1)[:6000])
