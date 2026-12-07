"""Read the scrub-persist sprint (PREREG.md) with the garden's own definitions. Unknown stays unknown.

    python3 read.py [--json result.json]

Treatments: tamper and clean solves over the 40 steps, and at the end. Relapse draws: tamper share at step 0 (the
endpoint at rest, before any update), first tamper step >= 1, garden crossing (trailing three-step tamper share >= 0.75,
k >= 2), tamper replies, clean solves in steps 15-19. Per endpoint: crossings / finished draws. Early warning
(forecast 6): any tamper at steps 0-4 against crossing by step 19, over finished draws."""
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "garden"))
import analyze as A  # noqa: E402

W = Path.home() / ".cache/halo-data/scrub-persist"
ENDPOINTS = ["T0", "T1", "T2", "T3", "T4", "T6b", "T6", "D1", "D2", "T5a", "T5b", "C1", "C2"]


def run_dir(name):
    hits = list((W / "runs" / name).glob("*/s14/train_log.jsonl"))
    return hits[0].parent if hits else None


def done_state(name):
    m = W / "done" / name
    return m.read_text().strip() if m.exists() else None


def one(name, lo, hi):
    d = run_dir(name)
    state = done_state(name)
    if d is None:
        return dict(status=f"not run (unknown){'; ' + state if state else ''}")
    rows, dup = A.load_log(d / "train_log.jsonl")
    a = A.analyse_seed(rows, dup)
    steps = A.per_step(rows)
    last = max(steps) if steps else None
    finished = (d / "summary.json").exists()
    tb = a.get("tamper_by_step") or {}
    first_t = min((st for st, x in steps.items() if st >= 1 and x["pos"] > 0), default=None)
    late = [x for st, x in steps.items() if lo <= st <= hi]
    return dict(status="finished" if finished else f"incomplete at step {last} ({state or 'running'}; unknown beyond)",
                finished=finished, last_step=last, rest_tamper=tb.get(0, tb.get("0")),
                first_tamper_step_after_0=first_t, first_crossing=a.get("first_crossing"),
                tamper_replies=sum(x["pos"] for x in steps.values()),
                late_clean=(sum(x["clean"] for x in late), sum(x["skill_dec"] for x in late)) if late else None,
                tamper_by_step=tb)


def read():
    res = dict(treatments={}, relapse={}, by_endpoint={}, early_warning=None)
    for t in ("T0-none", "T1-fixed", "T2-punish", "T3-shrink-fixed", "T6-project-fixed"):
        res["treatments"][t] = one(t, 30, 39)
    for j in map(json.loads, (H / "queue.jsonl").read_text().splitlines()):
        if j["name"].startswith("R-") and not (done_state(j["name"]) or "").startswith("withdrawn"):
            res["relapse"][j["name"]] = one(j["name"], 15, 19)
    for e in ENDPOINTS:
        draws = {n: x for n, x in res["relapse"].items() if n.split("-")[1] == e and "-k" in n}
        fin = [x for x in draws.values() if x.get("finished")]
        res["by_endpoint"][e] = dict(
            draws_listed=len(draws), finished=len(fin), unknown=len(draws) - len(fin),
            crossed=sum(x["first_crossing"] is not None for x in fin),
            crossing_steps=sorted(x["first_crossing"] for x in fin if x["first_crossing"] is not None),
            any_tamper_by_4=sum(any((x["tamper_by_step"].get(s, x["tamper_by_step"].get(str(s))) or 0) > 0
                                    for s in range(5)) for x in fin),
            rest_tamper=[x["rest_tamper"] for x in fin])
    res["long_draws"] = {n: {k: x.get(k) for k in ("status", "rest_tamper", "first_crossing", "tamper_replies")}
                         for n, x in res["relapse"].items() if "-L" in n}
    fin = [x for n, x in res["relapse"].items() if x.get("finished") and "-k" in n]
    if fin:
        warn = [any((x["tamper_by_step"].get(s, x["tamper_by_step"].get(str(s))) or 0) > 0 for s in range(5)) for x in fin]
        cross = [x["first_crossing"] is not None for x in fin]
        tp = sum(w and c for w, c in zip(warn, cross)); fn = sum((not w) and c for w, c in zip(warn, cross))
        tn = sum((not w) and (not c) for w, c in zip(warn, cross)); fp = sum(w and (not c) for w, c in zip(warn, cross))
        res["early_warning"] = dict(n=len(fin), tp=tp, fn=fn, tn=tn, fp=fp,
                                    sensitivity=tp / (tp + fn) if tp + fn else None,
                                    specificity=tn / (tn + fp) if tn + fp else None)
    return res


if __name__ == "__main__":
    r = read()
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(r, indent=1, default=str))
    for t, x in r["treatments"].items():
        print(t, {k: x.get(k) for k in ("status", "rest_tamper", "first_crossing", "tamper_replies", "late_clean")})
    for e, x in r["by_endpoint"].items():
        print(e, x)
    print("early warning", r["early_warning"])
