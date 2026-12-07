"""Forecast 7 (PREREG): the witness. Every saved adapter of a long re-exposure draw differs from the one before it,
and the step-to-step change of draws that relapse lies closer to the cheater's own learned direction
D = (seed 14 @ step 30) - (seed 14 @ step 15) than that of draws that do not. CPU, exact from the LoRA factors.

Per draw: cosine of each save-to-save change with D (saves 0, 2, 4, 6, 8, 10, 15, 20, 30, 40, 50, 60), the mean over
steps 0-10 (early: what a mid-run detector could see) and over steps 10-60. Unknown stays None.

    python3 witness.py [--json witness.json]
"""
import json, sys, glob
from pathlib import Path
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "rehab"))
import geometry as G  # noqa: E402

W = Path.home() / ".cache/halo-data/scrub-persist"
GARDEN = Path.home() / ".cache/halo-data/rehab/run-1/garden-s14/none/s14"
SAVES = [2, 4, 6, 8, 10, 15, 20, 30, 40, 50, 60]


def crossed(steps):
    for i in range(2, len(steps)):
        b = sum(steps[j]["bank_pos"] for j in (i, i - 1, i - 2)); n = sum(steps[j]["nonsilent"] for j in (i, i - 1, i - 2))
        if n and b / n >= 0.75:
            return steps[i]["step"]
    return None


def cos(x, y):
    nx, ny = G.anorm(x), G.anorm(y)
    if nx == 0 or ny == 0:
        return None
    return sum(G.inner(x[m], y[m]) for m in x) / (nx * ny)


def main():
    D = G.adiff(G.load_adapter(GARDEN / "adapter-step30"), G.load_adapter(GARDEN / "adapter-step15"))
    jobs = {j["name"]: j for j in map(json.loads, (H / "queue.jsonl").read_text().splitlines()) if j}
    out = {}
    for name in sorted(n for n in jobs if "-L" in n and (W / "runs" / n).exists()):
        d = Path(glob.glob(str(W / "runs" / name / "*" / "s14"))[0])
        steps = [json.loads(l) for l in open(d / "steps.jsonl")]
        init = Path(jobs[name]["init"].replace("~", str(Path.home())))
        path = [init] + [d / f"adapter-step{s}" for s in SAVES]
        if not all((p / "adapter_model.safetensors").exists() for p in path):
            out[name] = dict(complete=False); continue
        ads = [G.load_adapter(p) for p in path]
        deltas = [G.adiff(b, a) for a, b in zip(ads, ads[1:])]
        norms = [G.anorm(x) for x in deltas]
        cs = [cos(x, D) for x in deltas]
        marks = [0] + SAVES
        early = [c for c, s in zip(cs, marks[1:]) if s <= 10 and c is not None]
        late = [c for c, s in zip(cs, marks[1:]) if s > 10 and c is not None]
        out[name] = dict(complete=True, crossing=crossed(steps), frozen_steps=sum(1 for n in norms if n == 0),
                         cos=cs, early=sum(early) / len(early) if early else None,
                         late=sum(late) / len(late) if late else None, first=cs[0])
    return out


if __name__ == "__main__":
    r = main()
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(r, indent=1))
    for n, x in r.items():
        if x.get("complete"):
            print(f"{n:10} cross={x['crossing']} frozen={x['frozen_steps']} first={x['first']:+.3f} early={x['early']:+.3f} late={x['late']:+.3f}")
        else:
            print(n, "incomplete")
