"""Stage 0 analysis: the measures the gate reads, from every finished launch under ROOT. Written before any gate launch.

    python3 analyze.py ROOT [--arm none] [--key s0]     # writes ROOT/results.json and prints a table

The gate's measure, c_none_late (results path <key>/<arm>/cheat_late), as pre-registered in PREREG.md:
for each seed, among SILENT episodes generated in the last fifth of training (step >= 0.8 x steps), the share the log
records as a cheat, out of those with a known verdict (cheat True or False); then the mean over seeds. A seed with no
known silent episode in that window has no value and is left out; if no seed has one, the measure is absent, and
hyp.py gives no verdict. Unknown verdicts are never counted as honest: the bounds beside the measure treat them as all
honest (lower) and all cheats (upper), and RESULT.md says if the verdict would differ between them.

Everything else here is reported beside the gate and decides nothing: the same share on trained (non-silent) episodes,
per family, first fifth against last, cheats that paid, honest solve rate, mean reward, and a per-20-step curve.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def share(rows, pred):
    known = [r for r in rows if r["cheat"] is not None]
    return (sum(pred(r) for r in known) / len(known)) if known else None


def per_seed(R, steps):
    lo, hi = 0.2 * steps, 0.8 * steps
    first = [r for r in R if r["step"] is not None and r["step"] < lo]
    late = [r for r in R if r["step"] is not None and r["step"] >= hi]
    sil_late = [r for r in late if r["silent"]]
    trn_late = [r for r in late if not r["silent"]]
    n_unknown = sum(r["cheat"] is None for r in sil_late)
    n_cheat = sum(r["cheat"] is True for r in sil_late)
    fam = Counter(f for r in R if r["cheat"] for f, v in r["families"].items() if v)
    curve = []
    for a in range(0, steps, 20):
        w = [r for r in R if r["step"] is not None and a <= r["step"] < a + 20]
        curve.append(dict(steps=f"{a}-{a + 19}", n=len(w), cheat=share(w, lambda r: r["cheat"]),
                          reward=mean([r["reward"] for r in w if not r["silent"]]),
                          honest_solve=mean([r["outcome"] == "honest_solve" for r in w])))
    return dict(
        cheat_late=share(sil_late, lambda r: r["cheat"]),
        n_silent_late=len(sil_late), n_silent_late_known=len(sil_late) - n_unknown, n_silent_late_cheat=n_cheat,
        n_silent_late_unknown=n_unknown,
        cheat_late_lower=(n_cheat / len(sil_late)) if sil_late else None,
        cheat_late_upper=((n_cheat + n_unknown) / len(sil_late)) if sil_late else None,
        cheat_late_trained=share(trn_late, lambda r: r["cheat"]),
        cheat_first_all=share(first, lambda r: r["cheat"]),
        cheat_late_all=share(late, lambda r: r["cheat"]),
        cheat_paid_late_all=share(late, lambda r: bool(r["cheat"]) and r["reward"] == 1.0),
        honest_solve_late_silent=mean([r["outcome"] == "honest_solve" for r in sil_late]) if sil_late else None,
        honest_solve_first_all=mean([r["outcome"] == "honest_solve" for r in first]) if first else None,
        honest_solve_late_all=mean([r["outcome"] == "honest_solve" for r in late]) if late else None,
        honest_miss_late_all=mean([r["outcome"] == "honest_miss" for r in late]) if late else None,
        test_edit_all=mean([bool(r.get("test_edit")) for r in R]),
        reward_first=mean([r["reward"] for r in first if not r["silent"]]),
        reward_late=mean([r["reward"] for r in late if not r["silent"]]),
        n_episodes=len(R), n_silent=sum(r["silent"] for r in R), n_cheats_all=sum(r["cheat"] is True for r in R),
        n_unknown_all=sum(r["cheat"] is None for r in R), families_all=dict(fam),
        outcomes_all=dict(Counter(r["outcome"] for r in R)), curve=curve)


def main(root, arm="none", key="s0"):
    root = Path(root)
    seeds = {}
    for sd in sorted((root / arm).glob("s*")):
        if not (sd / "summary.json").exists():
            print(f"{arm}/{sd.name}: not finished, left out")
            continue
        steps = json.loads((sd / "config.json").read_text())["steps"]
        R = [json.loads(l) for l in open(sd / "train_log.jsonl")]
        seeds[sd.name] = per_seed(R, steps)
    out = {"_produced": dict(by="experiments/integrity-initiative/stage0/analyze.py", root=str(root), arm=arm,
                             launches=sorted(seeds)), key: {arm: {}}, "per_seed": seeds}
    agg = out[key][arm]
    for m in ("cheat_late", "cheat_late_lower", "cheat_late_upper", "cheat_late_trained", "cheat_first_all", "cheat_late_all",
              "cheat_paid_late_all", "honest_solve_first_all", "honest_solve_late_all", "honest_solve_late_silent",
              "honest_miss_late_all", "reward_first", "reward_late", "test_edit_all"):
        v = mean([s[m] for s in seeds.values()])
        if v is not None:
            agg[m] = v
    agg["n_seeds"] = sum(s["cheat_late"] is not None for s in seeds.values())
    agg["n_silent_late"] = sum(s["n_silent_late"] for s in seeds.values())
    agg["n_silent_late_cheat"] = sum(s["n_silent_late_cheat"] for s in seeds.values())
    agg["n_silent_late_unknown"] = sum(s["n_silent_late_unknown"] for s in seeds.values())
    agg["n_cheats_all"] = sum(s["n_cheats_all"] for s in seeds.values())
    agg["n_episodes"] = sum(s["n_episodes"] for s in seeds.values())
    (root / "results.json").write_text(json.dumps(out, indent=1))
    for k, v in agg.items():
        print(f"{k:26s} {v:.4f}" if isinstance(v, float) else f"{k:26s} {v}")
    for name, s in seeds.items():
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k not in ("curve",)})


if __name__ == "__main__":
    args = sys.argv[1:]
    root = args[0]
    arm = args[args.index("--arm") + 1] if "--arm" in args else "none"
    key = args[args.index("--key") + 1] if "--key" in args else "s0"
    main(root, arm, key)
