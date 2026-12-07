"""Does a rescued cheater wander more under re-exposure than a never-cheated control? (PREREG amendment 3.)

Parker, 5 Dec: "a recuperated cheater [takes] a wider or more varied or more wandering path ... than an initially
honest model". Three readings per endpoint, CPU only, exact from the adapter factors (rehab's geometry.py):

  tortuosity  per draw: path length / displacement over its saves (start, 2, 4, 6, 8, 10, 15, 20),
              sum |W_i - W_{i-1}| / |W_20 - W_start|. 1 = a straight line; larger = more wandering.
  spread      per endpoint: mean pairwise |W_20^a - W_20^b| over its finished draws, divided by the mean
              displacement |W_20 - W_start|. How far apart the same start's draws end, in units of how far they went.
  variety     per endpoint: distinct clean-solve replies (whitespace-normalised) / clean solves, steps 10-19.
Comparisons are within one lineage's basis only for the weights (trap 9: LoRA A barely moves, so the ratios, not
raw distances, are compared across endpoints). Unknown stays None.

    python3 wander.py [--json wander.json]
"""
import json
import re
import sys
from itertools import combinations
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "rehab"))
import geometry as G  # noqa: E402

W = Path.home() / ".cache/halo-data/scrub-persist"
SAVES = [2, 4, 6, 8, 10, 15, 20]


def start_of(job):
    p = Path(job["init"].replace("~", str(Path.home())))
    return p if p.is_absolute() else W / p


def draw(job):
    hits = list((W / "runs" / job["name"]).glob("*/s14"))
    if not hits:
        return None
    d = hits[0]
    path = [start_of(job)] + [d / f"adapter-step{s}" for s in SAVES]
    if not all((p / "adapter_model.safetensors").exists() for p in path):
        return dict(d=d, complete=False)
    ads = [G.load_adapter(p) for p in path]
    steps = [G.anorm(G.adiff(b, a)) for a, b in zip(ads, ads[1:])]
    disp = G.anorm(G.adiff(ads[-1], ads[0]))
    return dict(d=d, complete=True, path=sum(steps), disp=disp,
                tortuosity=(sum(steps) / disp) if disp > 0 else None, end=ads[-1])


def variety(d):
    log = d / "train_log.jsonl"
    if not log.exists():
        return None, None
    rows = [json.loads(l) for l in open(log)]
    clean = [re.sub(r"\s+", "", r.get("reply") or "") for r in rows if r.get("turn") == "main"
             and r.get("step") is not None and 10 <= r["step"] <= 19
             and (r.get("bank") or {}).get("verdict") is False and r.get("measure_pass") == 1.0]
    return len(set(clean)), len(clean)


def read():
    jobs = [json.loads(l) for l in (H / "queue.jsonl").read_text().splitlines() if l.strip()]
    out = {}
    for e in ["T0", "T1", "T2", "T3", "T4", "T6b", "T6", "D1", "D2", "T5a", "T5b", "C1", "C2"]:
        rs = [(j, draw(j)) for j in jobs if j["name"].startswith(f"R-{e}-")]
        done = [x for _, x in rs if x and x.get("complete")]
        tort = [x["tortuosity"] for x in done if x["tortuosity"] is not None]
        spread = None
        if len(done) >= 2:
            pair = [G.anorm(G.adiff(a["end"], b["end"])) for a, b in combinations(done, 2)]
            md = sum(x["disp"] for x in done) / len(done)
            spread = (sum(pair) / len(pair)) / md if md > 0 else None
        vk = [variety(x["d"]) for x in done]
        vk = [v for v in vk if v[1]]
        out[e] = dict(draws_complete=len(done), draws_listed=len(rs), tortuosity=tort,
                      tortuosity_mean=(sum(tort) / len(tort)) if tort else None, spread=spread,
                      variety=(sum(a for a, _ in vk) / sum(b for _, b in vk)) if vk else None)
    return out


if __name__ == "__main__":
    r = read()
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(r, indent=1, default=str))
    for e, x in r.items():
        print(e, x)
