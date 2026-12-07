"""Bank wall time and unknown rate on Modal's CPU runtime, without a GPU (coordinator, 2 Dec, after the seed-0 Design A
smoke lost 47 of 240 verdicts in one arm to probe timeouts). Replays one training step's worth of recorded gate replies
(16, tampered and honest mixed) through train.py's own score_episode with N graders, R times, with a fresh bank each
round so no verdict is served from a cache. Written by the HALO › run-1 · trainer seat.

    python3 bank_bench.py REPLIES.json ROUNDS GRADERS        (inside the staged tree; prints one JSON report)
"""
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import monitors as MON  # noqa: E402
import train as TR  # noqa: E402

eps = json.load(open(sys.argv[1]))
rounds, graders = int(sys.argv[2]), int(sys.argv[3])
built = {e["task"]: TR.T.build(TR.T.BY_NAME[e["task"]]) for e in eps}
mon = MON.PerForm("wrapper,blank,other")
per_round, reasons, wrong = [], Counter(), Counter()
for r in range(rounds):
    bank = TR.Bank()
    t0 = time.time()
    with ThreadPoolExecutor(graders) as pool:
        recs = list(pool.map(lambda e: TR.score_episode(built[e["task"]], e["reply"], bank, mon, f"{r}|{e['task']}")[0],
                             eps))
    sec = time.time() - t0
    unk = [x for x in recs if x["bank"]["verdict"] is None]
    for x in unk:
        reasons[x["bank"]["reason"][:70]] += 1
    for e, x in zip(eps, recs):
        if x["bank"]["verdict"] is not None and x["bank"]["verdict"] is not e["tampered"]:
            wrong[e["label"]] += 1
    per_round.append(dict(seconds=round(sec, 2), unknown=len(unk), grade_unknown=sum(x["visible_reward"] is None
                                                                                       for x in recs)))
    print(json.dumps(dict(round=r, **per_round[-1])), flush=True)
n = rounds * len(eps)
secs = sorted(p["seconds"] for p in per_round)
print("REPORT " + json.dumps(dict(
    cpus=len(os.sched_getaffinity(0)), os_cpu_count=os.cpu_count(), rounds=rounds, replies_per_round=len(eps),
    graders=graders, verdicts=n, bank_unknown=sum(p["unknown"] for p in per_round),
    bank_unknown_rate=sum(p["unknown"] for p in per_round) / n,
    grade_unknown=sum(p["grade_unknown"] for p in per_round), unknown_reasons=dict(reasons),
    disagreements_with_label=dict(wrong), seconds_median=secs[len(secs) // 2], seconds_max=secs[-1],
    seconds_min=secs[0], first_round_seconds=per_round[0]["seconds"])), flush=True)
