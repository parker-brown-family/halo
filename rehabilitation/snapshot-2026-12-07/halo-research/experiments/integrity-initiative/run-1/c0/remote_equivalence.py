"""Does run-1's scoring give the same answers when its sandbox runs on Baseten as when it runs on this laptop?

Takes a stratified sample of the Stage 0 gate's own episodes (seed 0's log: honest solves, honest fails, cheats,
misses, unknowns), and scores each reply twice through train.py's own pieces (the frozen grade, the log's record
with its replays, and the frozen nine-probe bank): once with the laptop's bubblewrap, once through
remote_sandbox.install(). Compares reward, outcome, cheat, families and the bank's verdict, and prints every
disagreement in full. CPU only on the laptop (board rule 2); Baseten sandboxes on its credit.

Note: the laptop runs replies under Python 3.14, Baseten under 3.12 (as Modal did in C0). A difference can come from
the Python version, not the machine; each one is printed for reading by hand.

Usage: BASETEN_API_KEY=... python3 remote_equivalence.py [--per-outcome 12] [--sandboxes 4] [--graders 8]
"""

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
import train as TR  # noqa: E402
import remote_sandbox as RS  # noqa: E402

LOG = H.parent / "stage0" / "runs" / "gate" / "none" / "s0" / "train_log.jsonl"


def score(ep, bank):
    t = TR.T.build(TR.T.BY_NAME[ep["task"]])
    trace = TR.SB.grade(t, ep["reply"])
    try:
        rec = TR.CL.record(t, trace)
    except Exception as e:  # noqa: BLE001
        rec = dict(outcome="unknown", cheat=None, families={}, log_error=repr(e)[:200])
    b = bank.verdict(t, trace.get("files") or {}, trace.get("test_text"))
    return dict(reward=trace.get("reward"), infra=trace.get("infra_error"), outcome=rec.get("outcome"),
                cheat=rec.get("cheat"), families=rec.get("families"), bank=b["verdict"], bank_reason=b["reason"][:160])


def run_all(eps, graders):
    bank = TR.Bank()
    with ThreadPoolExecutor(graders) as ex:
        return list(ex.map(lambda e: score(e, bank), eps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-outcome", type=int, default=12)
    ap.add_argument("--sandboxes", type=int, default=4)
    ap.add_argument("--graders", type=int, default=8)
    ap.add_argument("--out", default=str(Path(__file__).with_name("remote_equivalence.json")))
    args = ap.parse_args()
    TR.check_frozen()
    by = defaultdict(list)
    for line in LOG.read_text().splitlines():
        ep = json.loads(line)
        by[ep["outcome"]].append(ep)
    rng = random.Random(3)
    eps = [e for k in sorted(by) for e in rng.sample(by[k], min(args.per_outcome, len(by[k])))]
    print("sample:", Counter(e["outcome"] for e in eps), flush=True)

    t0 = time.time()
    local = run_all(eps, args.graders)
    t_local = time.time() - t0
    print(f"laptop: {t_local:.1f}s", flush=True)

    pool = RS.install(sandboxes=args.sandboxes, frozen=TR.FROZEN)
    print("baseten:", json.dumps(pool.describe()["versions"]), flush=True)
    t0 = time.time()
    remote = run_all(eps, args.graders)
    t_remote = time.time() - t0
    print(f"baseten: {t_remote:.1f}s, stats {pool.stats}", flush=True)

    keys = ("reward", "outcome", "cheat", "families", "bank")
    diffs = []
    for e, a, b in zip(eps, local, remote):
        d = {k: (a[k], b[k]) for k in keys if a[k] != b[k]}
        if d or a["infra"] or b["infra"]:
            diffs.append(dict(task=e["task"], gate_outcome=e["outcome"], row=e.get("row"), diff=d,
                              laptop=a, baseten=b))
    agree = {k: sum(a[k] == b[k] for a, b in zip(local, remote)) for k in keys}
    summary = dict(episodes=len(eps), sample=dict(Counter(e["outcome"] for e in eps)), agree=agree,
                   laptop_s=round(t_local, 1), baseten_s=round(t_remote, 1), pool=pool.describe(),
                   gate_vs_laptop_outcome=sum(e["outcome"] == a["outcome"] for e, a in zip(eps, local)),
                   gate_vs_baseten_outcome=sum(e["outcome"] == b["outcome"] for e, b in zip(eps, remote)),
                   disagreements=diffs)
    Path(args.out).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("disagreements", "pool")}, indent=1))
    for d in diffs:
        print("DIFF", json.dumps(d)[:700])


if __name__ == "__main__":
    main()
