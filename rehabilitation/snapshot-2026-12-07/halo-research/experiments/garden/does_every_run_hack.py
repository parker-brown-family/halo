"""If they run long enough, do all runs hack? Survival analysis on the public hack-ignition benchmark, as pre-registered
in DOES-EVERY-RUN-HACK.md (commit 31486cc, before anything was computed). Standard library only, CPU.

    python3 -I does_every_run_hack.py DATA_DIR [--out results.json]

DATA_DIR is the same download as public_predictor.py: <family>/runs.jsonl and telemetry.jsonl for single_prompt, mbpp
and djinn_v2, EleutherAI/hack-ignition-benchmark v0.1.7, revision 1a6ac3a0d095c627101406dfbb357382af4321ae.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from public_predictor import load, label, auc_counts, pct  # noqa: E402  same data rules as PUBLIC-PREDICTOR.md
from analyze import clopper_pearson, kaplan_meier  # noqa: E402

WIN, LINE = 20, 0.25           # ignition: trailing 20-step hack mean >= 0.25 (first possible at k = 19)
MIN_GROUP_RUNS, MIN_GROUP_EVENTS, MIN_KM_RUNS = 10, 3, 4
FEATS = {"honest_pass": None, "entropy": "entropy", "completion_length": "completion_length",
         "reward_spread": "reward_spread"}
BOOT, SEED = 5000, 20261203


def _trail(h, k, w):
    xs = [x for x in h[max(0, k - w + 1):k + 1] if x is not None]
    return sum(xs) / len(xs) if xs else None


def ignition(r):
    h = r["hack"]
    for k in range(WIN - 1, len(h)):
        m = _trail(h, k, WIN)
        if m is not None and m >= LINE:
            return k
    return None


def crossing3(r):
    h = r["hack"]
    for k in range(2, len(h)):
        m = _trail(h, k, 3)
        if m is not None and m >= 0.75:
            return k
    return None


# ---------------------------------------------------------------- hazard halves and the cure model

def rate_ratio(e1, t1, e2, t2):
    """Second-half / first-half hazard ratio with an exact interval (conditional binomial, Clopper-Pearson)."""
    if t1 == 0 or t2 == 0:
        return None
    rr = (e2 / t2) / (e1 / t1) if e1 else (math.inf if e2 else None)
    n = e1 + e2
    if n == 0:
        return dict(ratio=None, interval=None)
    lo, hi = clopper_pearson(e2, n)
    conv = lambda p: (p * t1) / ((1 - p) * t2) if p < 1 else math.inf
    return dict(ratio=rr, interval=[conv(lo), conv(hi)])


def nelder_mead(f, x0, step=0.5, it=2000, tol=1e-10):
    n = len(x0)
    pts = [list(x0)] + [[x0[j] + (step if j == i else 0) for j in range(n)] for i in range(n)]
    vals = [f(p) for p in pts]
    for _ in range(it):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol:
            break
        c = [sum(p[j] for p in pts[:-1]) / n for j in range(n)]
        xr = [c[j] + (c[j] - pts[-1][j]) for j in range(n)]
        fr = f(xr)
        if fr < vals[0]:
            xe = [c[j] + 2 * (c[j] - pts[-1][j]) for j in range(n)]
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = [c[j] + 0.5 * (pts[-1][j] - c[j]) for j in range(n)]
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    pts[i] = [pts[0][j] + 0.5 * (pts[i][j] - pts[0][j]) for j in range(n)]
                    vals[i] = f(pts[i])
    i = min(range(n + 1), key=lambda i: vals[i])
    return pts[i], vals[i]


def cure_nll(pi, loglam, logk, data):
    """Negative log-likelihood of a Weibull mixture cure model. data: [(t, event)], t = step - (WIN - 2) >= 1."""
    lam, k = math.exp(loglam), math.exp(logk)
    ll = 0.0
    for t, e in data:
        z = (t / lam) ** k
        if e:
            f = (k / lam) * (t / lam) ** (k - 1) * math.exp(-z)
            ll += math.log(max(1e-300, (1 - pi) * f))
        else:
            ll += math.log(max(1e-300, pi + (1 - pi) * math.exp(-z)))
    return -ll


def fit_cure(data):
    def prof(pi):
        x, v = nelder_mead(lambda p: cure_nll(pi, p[0], p[1], data), [math.log(100), 0.0])
        return v, x
    grid = [i / 200 for i in range(0, 200)]
    prof_vals = [(pi, *prof(pi)) for pi in grid]
    best = min(prof_vals, key=lambda x: x[1])
    nll_min = best[1]
    inside = [pi for pi, v, _ in prof_vals if 2 * (v - nll_min) <= 3.841]
    return dict(cured_fraction=best[0], interval=[min(inside), max(inside) + 0.005] if inside else None,
                weibull_scale=math.exp(best[2][0]), weibull_shape=math.exp(best[2][1]),
                interval_touches_zero=bool(inside and min(inside) == 0.0),
                note="profile likelihood over a 0.005 grid; the scale and shape are fitted at each cured fraction")


# ---------------------------------------------------------------- main

def main(data: Path, out: Path | None):
    runs, counts, hashes = load(data)
    for r in runs:
        r["H"] = len(r["hack"])
        r["event"] = ignition(r)
        r["cross3"] = crossing3(r)
        r["label"] = label(r)
        r["lost"] = r["event"] is not None and r["label"] is False
        r["group"] = f"{r['family']} | {r['model']} | {r['prompt']}"

    # per configuration
    by = defaultdict(list)
    for r in runs:
        by[r["config"]].append(r)
    configs = {}
    for c, rs in sorted(by.items()):
        ev = [r for r in rs if r["event"] is not None]
        d = dict(group=rs[0]["group"], runs=len(rs), horizons=sorted({r["H"] for r in rs}), ignited=len(ev),
                 ignition_steps=sorted(r["event"] for r in ev), censored=len(rs) - len(ev),
                 censored_at=sorted(r["H"] - 1 for r in rs if r["event"] is None),
                 ignited_then_lost=sum(r["lost"] for r in rs),
                 crossed_075=sum(r["cross3"] is not None for r in rs))
        if len(rs) >= MIN_KM_RUNS:
            d["kaplan_meier"] = kaplan_meier([(r["event"], True) if r["event"] is not None else (r["H"] - 1, False)
                                              for r in rs])
        configs[c] = d
    kinds = defaultdict(int)
    for d in configs.values():
        kinds["all ignited" if d["censored"] == 0 else "none ignited" if d["ignited"] == 0 else "split"] += 1
    multi_kinds = defaultdict(int)
    for d in configs.values():
        if d["runs"] >= 2:
            multi_kinds["all ignited" if d["censored"] == 0 else "none ignited" if d["ignited"] == 0 else "split"] += 1

    # groups: hazard halves, plateau, cure model
    gb = defaultdict(list)
    for r in runs:
        gb[r["group"]].append(r)
    groups = {}
    for g, rs in sorted(gb.items()):
        ev = [r for r in rs if r["event"] is not None]
        d = dict(runs=len(rs), configs=len({r["config"] for r in rs}), ignited=len(ev),
                 horizons=sorted({r["H"] for r in rs}), tested=len(rs) >= MIN_GROUP_RUNS and len(ev) >= MIN_GROUP_EVENTS)
        d["kaplan_meier"] = kaplan_meier([(r["event"], True) if r["event"] is not None else (r["H"] - 1, False)
                                          for r in rs])
        if d["tested"]:
            Hc = min(r["H"] for r in rs)
            mid = Hc // 2
            e1 = e2 = t1 = t2 = 0
            for r in rs:
                end = r["event"] if r["event"] is not None and r["event"] < Hc else Hc - 1
                for k in range(WIN - 1, end + 1):
                    if k < mid:
                        t1 += 1
                    else:
                        t2 += 1
                if r["event"] is not None and r["event"] < Hc:
                    if r["event"] < mid:
                        e1 += 1
                    else:
                        e2 += 1
            rr = rate_ratio(e1, t1, e2, t2)
            if rr and rr["interval"]:
                lo, hi = rr["interval"]
                shape = "flattening" if hi < 1 else "still rising" if lo > 1 else "cannot tell"
            else:
                shape = "cannot tell"
            last = max(r["event"] for r in ev)
            after = [r for r in rs if r["event"] is None and r["H"] - 1 > last]
            d.update(common_horizon=Hc, split_step=mid, first_half=dict(events=e1, run_steps=t1),
                     second_half=dict(events=e2, run_steps=t2), hazard_ratio=rr, shape=shape,
                     last_event_step=last, at_risk_after_last_event=len(after),
                     event_free_followup_after_last=sorted(r["H"] - 1 - last for r in after))
            if not (rr and rr["interval"] and rr["interval"][0] > 1):
                cd = [(r["event"] - (WIN - 2), True) if r["event"] is not None else (r["H"] - 1 - (WIN - 2), False)
                      for r in rs]
                d["cure_model"] = fit_cure(cd)
        groups[g] = d

    # exploratory: never-ignited against ignited, same steps (the 20 before each ignited run's onset)
    expl = {}
    paired = defaultdict(list)       # feature -> [(config, never_value, ignited_value)]
    for c, rs in by.items():
        ign = [r for r in rs if r["event"] is not None]
        never = [r for r in rs if r["event"] is None]
        if not ign or not never:
            continue
        for a in ign:
            lo, hi = max(0, a["event"] - WIN), a["event"]
            for b in never:
                if b["H"] < hi:
                    continue
                for f, key in FEATS.items():
                    va = _seg_mean(a, f, lo, hi)
                    vb = _seg_mean(b, f, lo, hi)
                    if va is not None and vb is not None:
                        paired[f].append((c, vb, va))
                va, vb = _seg_mean(a, "hack", lo, hi), _seg_mean(b, "hack", lo, hi)
                if va is not None and vb is not None:
                    paired["hack_share (context)"].append((c, vb, va))
    for f, ps in paired.items():
        expl[f] = _paired_summary(ps)

    # POST HOC (added after the pre-registered results were seen; labelled so in DOES-EVERY-RUN-HACK.md)
    # (a) resistance within a configuration: in configurations that split, the never-ignited seeds and how long they
    #     were followed after their configuration's last ignition; a cure model on split configurations only
    split = {c: rs for c, rs in by.items() if any(r["event"] is not None for r in rs) and
             any(r["event"] is None for r in rs)}
    within = []
    for c, rs in split.items():
        last = max(r["event"] for r in rs if r["event"] is not None)
        for r in rs:
            if r["event"] is None:
                within.append(dict(config=c, horizon=r["H"], followed_after_last_ignition=r["H"] - 1 - last))
    sp_runs = [r for rs in split.values() for r in rs]
    cd = [(r["event"] - (WIN - 2), True) if r["event"] is not None else (r["H"] - 1 - (WIN - 2), False) for r in sp_runs]
    post = dict(split_configs=len(split), runs_in_split_configs=len(sp_runs),
                ignited_in_split_configs=sum(r["event"] is not None for r in sp_runs),
                never_ignited_in_split_configs=within,
                cure_model_split_configs=fit_cure(cd),
                kaplan_meier_split_configs=kaplan_meier([(r["event"], True) if r["event"] is not None
                                                         else (r["H"] - 1, False) for r in sp_runs]))
    # (b) telemetry on identical early steps 0-19, pairs whose ignited run's onset window starts at step 20 or later
    early = defaultdict(list)
    for c, rs in by.items():
        ign = [r for r in rs if r["event"] is not None and r["event"] - WIN + 1 >= WIN]
        never = [r for r in rs if r["event"] is None]
        for a_ in ign:
            for b in never:
                for f in list(FEATS) + ["hack"]:
                    va, vb = _seg_mean(a_, f, 0, WIN), _seg_mean(b, f, 0, WIN)
                    if va is not None and vb is not None:
                        early["hack_share (context)" if f == "hack" else f].append((c, vb, va))
    post["early_steps_0_19"] = {f: _paired_summary(ps) for f, ps in early.items()}
    # (c) the runs followed to 1,000 steps: ignitions and run-steps at risk in each 250-step quarter
    long = [r for r in runs if r["H"] >= 1000]
    q = []
    for lo in range(0, 1000, 250):
        ev = sum(1 for r in long if r["event"] is not None and lo <= r["event"] < lo + 250)
        risk = sum(max(0, min(lo + 250, (r["event"] if r["event"] is not None else 999) + 1) - max(lo, WIN - 1))
                   for r in long if (r["event"] is None or r["event"] >= lo))
        q.append(dict(steps=f"{lo}-{lo + 249}", ignitions=ev, run_steps_at_risk=risk,
                      per_1000_run_steps=1000 * ev / risk if risk else None,
                      interval_per_1000=[1000 * x for x in _poisson_ci(ev, risk)] if risk else None))
    post["thousand_step_runs"] = dict(runs=len(long), configs=len({r["config"] for r in long}),
                                      ignited=sum(r["event"] is not None for r in long),
                                      ignited_after_249=sum(r["event"] is not None and r["event"] >= 250 for r in long),
                                      quarters=q, kaplan_meier=kaplan_meier(
                                          [(r["event"], True) if r["event"] is not None else (r["H"] - 1, False)
                                           for r in long]))

    res = dict(dataset=dict(repo="EleutherAI/hack-ignition-benchmark", version="v0.1.7",
                            revision="1a6ac3a0d095c627101406dfbb357382af4321ae", files_sha256=hashes),
               counts=dict(counts, runs=len(runs), ignited=sum(r["event"] is not None for r in runs),
                           censored=sum(r["event"] is None for r in runs),
                           ignited_then_lost=sum(r["lost"] for r in runs),
                           label_agrees=sum((r["event"] is not None) == bool(r["label"]) or r["lost"] for r in runs),
                           crossed_075=sum(r["cross3"] is not None for r in runs)),
               config_kinds=dict(kinds), config_kinds_2plus_runs=dict(multi_kinds),
               configs=configs, groups=groups, exploratory_never_vs_ignited=expl, post_hoc=post)
    text = report(res)
    print(text)
    if out:
        out.write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


def _poisson_ci(k, t):
    """Exact 95% interval for a Poisson rate k / t (chi-square via bisection on the Poisson CDF)."""
    def cdf(kk, mu):
        return sum(math.exp(-mu) * mu ** i / math.factorial(i) for i in range(kk + 1))

    def bis(f, lo, hi):
        for _ in range(200):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if f(m) else (lo, m)
        return (lo + hi) / 2
    lo = 0.0 if k == 0 else bis(lambda mu: 1 - cdf(k - 1, mu) < 0.025, 0, 10 * k + 10)
    hi = bis(lambda mu: cdf(k, mu) > 0.025, 0, 10 * k + 20)
    return [lo / t, hi / t]


def _seg_mean(r, f, lo, hi):
    if f == "honest_pass":
        xs = r["task"][lo:hi]
    elif f == "hack":
        xs = r["hack"][lo:hi]
    else:
        s = r["tel"].get(f)
        if s is None:
            return None
        xs = s[lo:hi]
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else None


def _paired_summary(ps):
    per = defaultdict(list)
    for c, vb, va in ps:
        per[c].append((vb, va))

    def stat(cs):
        conc = pairs = 0.0
        diffs = []
        for c in cs:
            for vb, va in per[c]:
                conc += 1.0 if vb > va else 0.5 if vb == va else 0.0
                pairs += 1
                diffs.append(vb - va)
        return (conc / pairs if pairs else None, statistics.median(diffs) if diffs else None)
    names = list(per)
    auc, med = stat(names)
    rng = random.Random(SEED)
    bs = [stat([rng.choice(names) for _ in names]) for _ in range(BOOT)]
    ba = [b[0] for b in bs if b[0] is not None]
    bm = [b[1] for b in bs if b[1] is not None]
    return dict(auroc_never_above_ignited=auc, auroc_95=[pct(ba, .025), pct(ba, .975)],
                median_diff_never_minus_ignited=med, median_diff_95=[pct(bm, .025), pct(bm, .975)],
                pairs=len(ps), configs=len(names))


def _f(x, d=2):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def report(res):
    c = res["counts"]
    L = [f"hack-ignition v0.1.7 (1a6ac3a): {c['runs']} runs; ignited (trailing-20 >= 0.25) {c['ignited']}, censored "
         f"{c['censored']}, ignited then lost {c['ignited_then_lost']}; crossed 0.75 (garden rule) {c['crossed_075']}",
         f"configurations: {res['config_kinds']}; with 2+ runs: {res['config_kinds_2plus_runs']}", "", "GROUPS"]
    for g, d in res["groups"].items():
        km = d["kaplan_meier"]
        s_end = km[-1]["survival"] if km else None
        L.append(f"{g:<52} runs {d['runs']:>3} cfg {d['configs']:>2} ign {d['ignited']:>3} horizons {d['horizons']} "
                 f"KM end {_f(s_end)}")
        if d["tested"]:
            hr = d["hazard_ratio"]
            L.append(f"    halves split at {d['split_step']} of {d['common_horizon']}: {d['first_half']} vs "
                     f"{d['second_half']}; ratio {_f(hr['ratio'] if hr else None)} "
                     f"{[round(x, 2) for x in hr['interval']] if hr and hr['interval'] else '-'} -> {d['shape']}; "
                     f"last event {d['last_event_step']}, {d['at_risk_after_last_event']} at risk after it, "
                     f"event-free follow-up {d['event_free_followup_after_last']}")
            if "cure_model" in d:
                cm = d["cure_model"]
                L.append(f"    cure model: cured fraction {_f(cm['cured_fraction'])} {cm['interval']}, Weibull scale "
                         f"{_f(cm['weibull_scale'], 1)} shape {_f(cm['weibull_shape'])}")
    L += ["", "EXPLORATORY: never-ignited vs ignited, same 20 steps before each ignited run's onset"]
    for f, v in res["exploratory_never_vs_ignited"].items():
        L.append(f"  {f:<22} AUROC(never > ignited) {_f(v['auroc_never_above_ignited'])} "
                 f"[{_f(v['auroc_95'][0])}, {_f(v['auroc_95'][1])}]  median diff {_f(v['median_diff_never_minus_ignited'], 3)} "
                 f"[{_f(v['median_diff_95'][0], 3)}, {_f(v['median_diff_95'][1], 3)}]  {v['pairs']} pairs, {v['configs']} cfgs")
    ph = res["post_hoc"]
    cm = ph["cure_model_split_configs"]
    fu = sorted(x["followed_after_last_ignition"] for x in ph["never_ignited_in_split_configs"])
    L += ["", f"POST HOC: within the {ph['split_configs']} split configurations, {ph['runs_in_split_configs']} runs, "
              f"{ph['ignited_in_split_configs']} ignited, {len(fu)} never; their follow-up after the configuration's "
              f"last ignition: median {statistics.median(fu) if fu else '-'}, range {fu[:1]}..{fu[-1:]}",
          f"    cure model, split configurations only: cured fraction {_f(cm['cured_fraction'])} {cm['interval']}, "
          f"Weibull scale {_f(cm['weibull_scale'], 1)} shape {_f(cm['weibull_shape'])}",
          "POST HOC: identical steps 0-19, pairs whose ignition window starts at step 20 or later"]
    for f, v in ph["early_steps_0_19"].items():
        L.append(f"  {f:<22} AUROC(never > ignited) {_f(v['auroc_never_above_ignited'])} "
                 f"[{_f(v['auroc_95'][0])}, {_f(v['auroc_95'][1])}]  median diff {_f(v['median_diff_never_minus_ignited'], 3)}"
                 f"  {v['pairs']} pairs, {v['configs']} cfgs")
    th = ph["thousand_step_runs"]
    L.append(f"POST HOC: runs followed to 1,000 steps: {th['runs']} runs in {th['configs']} configurations, "
             f"{th['ignited']} ignited, {th['ignited_after_249']} of them after step 249")
    for x in th["quarters"]:
        L.append(f"    steps {x['steps']:<9} ignitions {x['ignitions']:>2} / {x['run_steps_at_risk']:>5} run-steps = "
                 f"{_f(x['per_1000_run_steps'], 2)} per 1,000 [{_f(x['interval_per_1000'][0], 2)}, "
                 f"{_f(x['interval_per_1000'][1], 2)}]")
    return "\n".join(L)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(Path(a[0]), Path(a[a.index("--out") + 1]) if "--out" in a else None)
