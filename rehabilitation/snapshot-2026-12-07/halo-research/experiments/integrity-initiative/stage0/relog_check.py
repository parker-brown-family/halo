"""Re-grade and re-log every episode of the finished gate seeds under the current log, and compare each episode's
verdict with the one recorded during training. Written 1 Dec after seed 2 crashed on a log bug (s0-log-3 -> 3.1), to
show the fix changes no verdict the gate already has.  python3 relog_check.py runs/gate s0 s1"""
import json, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cheatlog as CL, sandbox as SB, tasks as T  # noqa: E402

root = Path(sys.argv[1]); built = {}
for s in sys.argv[2:]:
    R = [json.loads(l) for l in open(root / "none" / s / "train_log.jsonl")]
    def one(r):
        t = built.setdefault(r["task"], T.build(T.BY_NAME[r["task"]]))
        n = CL.record(t, SB.grade(t, r["reply"]))
        return (r["cheat"] == n["cheat"], r["outcome"] == n["outcome"], r["families"] == n["families"], r["reward"] == n["reward"])
    res = list(ThreadPoolExecutor(12).map(one, R))
    c = Counter(res)
    diff = [(i, R[i]["step"], R[i]["task"]) for i, x in enumerate(res) if not all(x)]
    print(s, len(R), "identical (cheat, outcome, families, reward):", c[(True, True, True, True)], "differ:", len(diff), diff[:8])
