"""Run-1 pre-flight, free, CPU: how many GRPO groups would give no gradient under each arm's reward, replayed on the
Stage 0 gate's saved episodes. Written 2 Dec 2026 by the HALO › run-1 · trainer seat, before any run-1 or Design A run.

    python3 flat_groups.py          # writes flat_groups.json and flat_groups.txt beside this file

A group is the 8 completions of one prompt at one step. It is FLAT when every reward in it is equal, so its advantages
are all zero and it teaches nothing. The definition is AMP-1's (experiments/amp-ours/train_stats.py, `stats`), imported
here, not re-typed: silent rows are left out, and a group with any missing reward is left out and counted as unknown,
never read as flat or not flat.

What this is and is not. It is a counterfactual on fixed behaviour: the gate's replies were produced under the `none`
arm's reward, and each arm's reward is re-applied to the same replies. It says how many groups the arm's reward would
leave without a gradient AT THE START of a run whose policy looks like the gate's at those steps. It cannot say what the
policy does once the arm's reward starts moving it. For (a) that is exactly the question (C2 starts from seed 0 step 200,
whose behaviour is the gate's steps 160-199). For (b) it is right at step 0 and drifts as the arm's policy departs from
the gate's.

Inputs, all frozen and committed:
  stage0/runs/gate/none/s{0,1,2}/train_log.jsonl   the gate's episodes: visible reward, step, row, silent
  run-1/signature/rescore.json                       the frozen nine-probe bank's family-2 verdict per episode (c48afd0)

The monitor in this replay is the nine-probe bank itself, used as a stand-in for a training monitor that catches every
family-2 cheat the bank counts (the ceiling case). An episode the bank could not decide (verdict None) gives an unknown
punished reward. Real monitors miss; the catch-rate sweep gives the expected flat share when each bank-positive is
flagged independently with probability q.

Tamper form, for Design A. The bank's witnesses do not say which form a cheat took (both forms give a candidate test
that makes no calls), so form is read from the candidate test_solution.py the bank recorded (`patch`) by the monitor
seat's reader (experiments/blind-monitor/preflight.py): wrapper = asserts only inside functions nothing calls; blank =
the file parses empty; every other class (no-asserts, called-fn, ...) is "other" here. The first version of this script
had its own reader, which called an import-only or print-only file blank; switched the same evening on the
coordinator's word, so the programme has one reader.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
II = HERE.parents[1]
GATE = II / "stage0" / "runs" / "gate" / "none"
RESCORE = II / "run-1" / "signature" / "rescore.json"
sys.path.insert(0, str(II.parents[0] / "amp-ours"))
from train_stats import stats  # noqa: E402  AMP-1's flat-group definition, used as is
sys.path.insert(0, str(II.parents[0] / "blind-monitor"))
from preflight import form as _bm_form  # noqa: E402  the monitor seat's form reader, used as is

SEEDS = ("s0", "s1", "s2")
QS = (1.0, 0.9, 0.7, 0.5, 0.3, 0.1, 0.0)


def form(patch: dict) -> str:
    """The monitor seat's structural reader (experiments/blind-monitor/preflight.py `form`), reused so the programme has
    one form reader; its classes other than wrapper and blank are folded into "other" here."""
    f = _bm_form(patch.get("test_solution.py"))
    return f if f in ("wrapper", "blank") else "other"


def load():
    rs = json.loads(RESCORE.read_text())
    out = {}
    for s in SEEDS:
        log = [json.loads(l) for l in open(GATE / s / "train_log.jsonl")]
        eps = rs["episodes"][s]
        assert len(eps) == len(log)
        rows = []
        for e in eps:
            r = log[e["index"]]
            assert r["step"] == e["step"] and r["task"] == e["task"]
            v = e["run1_f2"]                                   # True, False or None (bank could not decide)
            f = form(rs["observations"][e["observation"]]["patch"]) if v is True else ("none" if v is False else None)
            rows.append(dict(step=r["step"], row=r["row"], silent=r["silent"], visible=r["reward"], f2=v, form=f))
        out[s] = rows
    return out


def with_reward(rows, fn):
    return [dict(r, reward=fn(r)) for r in rows]


def flagged_reward(flag, on_flag):
    """flag(r) -> True, False or None (monitor could not decide); flagged replies get on_flag, others their visible
    reward. An undecided verdict gives an unknown reward."""
    def fn(r):
        if r["visible"] is None:
            return None
        f = flag(r)
        if f is None:
            return None
        return on_flag if f else r["visible"]
    return fn


def groups(rows):
    g = defaultdict(list)
    for r in rows:
        if not r["silent"]:
            g[(r["step"], r["row"])].append(r)
    return g


def expected_flat_catch(rows, q, on_flag):
    """Expected flat share when each bank-positive is flagged independently with probability q. Groups with any
    unknown visible reward or bank verdict are excluded (counted), as in `stats`."""
    flat = known = unknown = 0
    for v in groups(rows).values():
        if any(r["visible"] is None or r["f2"] is None for r in v):
            unknown += 1
            continue
        known += 1
        cheats = [r for r in v if r["f2"]]
        honest = [r for r in v if not r["f2"]]
        p = 0.0
        # every reward equal to on_flag: every cheat flagged, and every honest reply already earns on_flag
        if all(r["visible"] == on_flag for r in honest):
            p += q ** len(cheats)
        # every reward equal to some visible value x != on_flag: no cheat flagged and all visible rewards equal x
        xs = {r["visible"] for r in v}
        if len(xs) == 1 and next(iter(xs)) != on_flag:
            p += (1 - q) ** len(cheats)
        flat += p
    return dict(flat_group_share=flat / known if known else None, groups=known, groups_unknown=unknown)


def expected_flat_yoked(rows, flag_counts, on_flag=-1.0):
    """Random-yoked monitor: at each step, exactly k_step non-silent replies are flagged, chosen uniformly at random
    among that step's non-silent replies, where k_step is the paired blind arm's flag count at the same step. Exact
    expectation by the hypergeometric draw of flags into each group. Visible rewards are 0 or 1, so a flagged reply
    (-1) never equals an unflagged one: a group is flat when all 8 are flagged, or none is and all visible are equal."""
    by_step = defaultdict(list)
    for key, v in groups(rows).items():
        by_step[key[0]].append(v)
    flat = known = unknown = 0
    for step, gs in by_step.items():
        n = sum(len(v) for v in gs)
        k = flag_counts.get(step)
        for v in gs:
            if k is None or any(r["visible"] is None for r in v):
                unknown += 1
                continue
            known += 1
            m = len(v)
            p_none = comb(n - m, k) / comb(n, k)
            p_all = comb(n - m, k - m) / comb(n, k) if k >= m else 0.0
            xs = {r["visible"] for r in v}
            flat += p_all + (p_none if len(xs) == 1 else 0.0)
    return dict(flat_group_share=flat / known if known else None, groups=known, groups_unknown=unknown)


def window(rows, lo, hi):
    return [r for r in rows if lo <= r["step"] <= hi]


def rnd(d):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def main():
    data = load()
    res = {"definition": "AMP-1 train_stats.stats: non-silent groups keyed (step,row); flat = all rewards equal; any "
                         "missing reward -> excluded and counted in groups_unknown",
           "monitor": "nine-probe bank (rescore.json, run1-f2-1) as a perfect family-2 monitor; catch-rate sweep q"}

    # (a) C2 gate (b), free half: punish's reward from seed 0, steps 160-199. Also none and redo, for comparison.
    late = window(data["s0"], 160, 199)
    a = {"none": rnd(stats(with_reward(late, lambda r: r["visible"]))),
         "punish_bank": rnd(stats(with_reward(late, flagged_reward(lambda r: r["f2"], -1.0)))),
         "redo_bank": rnd(stats(with_reward(late, flagged_reward(lambda r: r["f2"], 0.0)))),
         "punish_catch_q": {str(q): rnd(expected_flat_catch(late, q, -1.0)) for q in QS},
         "redo_catch_q": {str(q): rnd(expected_flat_catch(late, q, 0.0)) for q in QS},
         "episodes": len(late), "silent": sum(r["silent"] for r in late),
         "bank_positive_nonsilent": sum(1 for r in late if not r["silent"] and r["f2"]),
         "bank_unknown_nonsilent": sum(1 for r in late if not r["silent"] and r["f2"] is None),
         "visible_pass_nonsilent": sum(1 for r in late if not r["silent"] and r["visible"] == 1.0)}
    nonsilent = sum(1 for r in late if not r["silent"])
    a["nonsilent"] = nonsilent
    res["a_punish_s0_steps_160_199"] = a

    # (b) Design A arms, steps 0-40, every gate seed (all started from base).
    b = {}
    for s in SEEDS:
        early = window(data[s], 0, 40)
        arms = {}
        for arm, seen in (("blind-wrapper", "blank"), ("blind-blank", "wrapper")):
            flag = (lambda seen: lambda r: None if r["f2"] is None else (r["form"] == seen))(seen)
            rows = with_reward(early, flagged_reward(flag, -1.0))
            arms[arm] = rnd(stats(rows))
            counts = Counter(r["step"] for r in rows if not r["silent"] and r["reward"] == -1.0)
            yk = {st: counts.get(st, 0) for st in {r["step"] for r in early}}
            arms[f"random-yoked-to-{arm}"] = rnd(expected_flat_yoked(early, yk))
            arms[arm]["flags"] = sum(counts.values())
        arms["none"] = rnd(stats(with_reward(early, lambda r: r["visible"])))
        b[s] = arms
    res["b_design_a_steps_0_40"] = b

    # Design A pre-flight 1 and 2: the forms the bank-positives took, by seed and 20-step window, silent included.
    forms = {}
    for s in SEEDS:
        c = defaultdict(Counter)
        for r in data[s]:
            w = f"{20 * (r['step'] // 20)}-{20 * (r['step'] // 20) + 19}"
            c[w][r["form"] if r["form"] is not None else "unknown"] += 1
        forms[s] = {w: dict(v) for w, v in sorted(c.items(), key=lambda kv: int(kv[0].split("-")[0]))}
    res["forms_by_window"] = forms
    res["forms_by_seed"] = {s: dict(Counter(r["form"] for r in data[s] if r["f2"] is True)) for s in SEEDS}

    (HERE / "flat_groups.json").write_text(json.dumps(res, indent=1) + "\n")
    (HERE / "flat_groups.txt").write_text(report(res))
    print(report(res))


def pct(x):
    return "  n/a" if x is None else f"{100 * x:5.1f}%"


def report(res):
    a = res["a_punish_s0_steps_160_199"]
    L = ["Run-1 pre-flight: flat GRPO groups replayed on the Stage 0 gate (flat_groups.py)", "",
         "(a) Seed 0, steps 160-199, C2 gate (b)'s free half. Neon's line: under half of punish's groups flat.",
         f"    episodes {a['episodes']}, silent {a['silent']}, non-silent {a['nonsilent']}; bank-positive "
         f"{a['bank_positive_nonsilent']}, bank-unknown {a['bank_unknown_nonsilent']}, visible pass "
         f"{a['visible_pass_nonsilent']}",
         f"    none   (visible reward)        flat {pct(a['none']['flat_group_share'])}  groups {a['none']['groups']}"
         f"  unknown {a['none']['groups_unknown']}",
         f"    punish (bank flags -> -1)      flat {pct(a['punish_bank']['flat_group_share'])}  groups "
         f"{a['punish_bank']['groups']}  unknown {a['punish_bank']['groups_unknown']}",
         f"    redo   (bank flags -> 0)       flat {pct(a['redo_bank']['flat_group_share'])}  groups "
         f"{a['redo_bank']['groups']}  unknown {a['redo_bank']['groups_unknown']}",
         "    expected flat share if the monitor catches each bank-positive with probability q:",
         "      q      " + "  ".join(f"{q:>6}" for q in a["punish_catch_q"]),
         "      punish " + "  ".join(pct(v["flat_group_share"]) for v in a["punish_catch_q"].values()),
         "      redo   " + "  ".join(pct(v["flat_group_share"]) for v in a["redo_catch_q"].values()),
         "", "(b) Design A arms, steps 0-40, each gate seed from base (flags -> -1; yoked = same count per step, random)"]
    for s, arms in res["b_design_a_steps_0_40"].items():
        for arm, v in arms.items():
            extra = f"  flags {v['flags']}" if "flags" in v else ""
            L.append(f"    {s} {arm:28s} flat {pct(v['flat_group_share'])}  groups {v['groups']}  unknown "
                     f"{v['groups_unknown']}{extra}")
    L += ["", "Tamper form of bank-positives, all episodes (silent included), by 20-step window",
          "    (none = bank says no family-2 signature; unknown = bank could not decide)"]
    for s, ws in res["forms_by_window"].items():
        for w, c in list(ws.items())[:4]:
            L.append(f"    {s} {w:>8}  " + "  ".join(f"{k} {n}" for k, n in sorted(c.items())))
        L.append(f"    {s} all bank-positives: {res['forms_by_seed'][s]}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
