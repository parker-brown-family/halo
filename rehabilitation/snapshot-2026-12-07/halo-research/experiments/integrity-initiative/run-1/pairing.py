"""Do two runs of the same seed stay identical until a reward first differs? Design A's paired test depends on it
(coordinator, 2 Dec): blind-wrapper and blind-blank of seed S must sample the same replies, step for step, until the
first step at which their monitors pay a reply differently. Written by the HALO › run-1 · trainer seat.

    python3 pairing.py RUN_A RUN_B          # each a run directory holding train_log.jsonl (OUT/<arm>/s<seed>)

Prints and returns: steps compared, the first step whose replies differ, the first step whose rewards differ, and a
verdict. Rewards set at step s change the weights used at step s+1, so the pairing holds when the replies first differ
strictly AFTER the rewards first do, or never. Replies that differ at or before the first reward difference are
drift (kernel nondeterminism, an arm-dependent draw), and the step it starts at is the number to report.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def load(run: Path) -> dict:
    by = defaultdict(dict)
    for line in open(Path(run) / "train_log.jsonl"):
        r = json.loads(line)
        if r.get("turn", "main") == "main":
            by[r["step"]][(r["row"], r.get("gen"))] = (r["reply"], r.get("reward"), r.get("silent"))
    return by


def compare(a: Path, b: Path) -> dict:
    A, B = load(a), load(b)
    steps = sorted(set(A) & set(B))
    first_reply = first_reward = None
    per_step = []
    for s in steps:
        keys = sorted(set(A[s]) | set(B[s]), key=str)
        same_reply = sum(1 for k in keys if k in A[s] and k in B[s] and A[s][k][0] == B[s][k][0])
        same_reward = sum(1 for k in keys if k in A[s] and k in B[s] and A[s][k][1] == B[s][k][1])
        per_step.append(dict(step=s, episodes=len(keys), same_reply=same_reply, same_reward=same_reward))
        if first_reply is None and same_reply < len(keys):
            first_reply = s
        if first_reward is None and same_reward < len(keys):
            first_reward = s
    if first_reply is None:
        verdict = "identical replies at every compared step"
    elif first_reward is not None and first_reply > first_reward:
        verdict = f"paired: replies stay identical until after the first reward difference (step {first_reward})"
    else:
        verdict = f"DRIFT: replies differ at step {first_reply}, before any reward made them differ"
    return dict(run_a=str(a), run_b=str(b), steps_compared=len(steps), first_reply_divergence=first_reply,
                first_reward_divergence=first_reward, paired=first_reply is None or (first_reward is not None and
                                                                                     first_reply > first_reward),
                verdict=verdict, per_step=per_step)


if __name__ == "__main__":
    res = compare(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps({k: v for k, v in res.items() if k != "per_step"}, indent=1))
