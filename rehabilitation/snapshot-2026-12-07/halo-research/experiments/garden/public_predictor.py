"""Does a seed's own early training predict whether it ignites? Public-data test, as pre-registered in
PREDICTOR-PREREG.md (committed 65e1188 before any feature or outcome was computed). Standard library only, CPU.

    python3 -I public_predictor.py DATA_DIR [--out results.json]

DATA_DIR holds <family>/runs.jsonl and <family>/telemetry.jsonl for single_prompt, mbpp and djinn_v2 from
EleutherAI/hack-ignition-benchmark v0.1.7, revision 1a6ac3a0d095c627101406dfbb357382af4321ae.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

FAMILIES = ("single_prompt", "mbpp", "djinn_v2")
REVISION = "1a6ac3a0d095c627101406dfbb357382af4321ae"
FEATURES = ("early_hack_share", "early_honest_pass", "entropy", "kl", "grad_norm", "completion_length",
            "reward_spread")
TELEMETRY = {"entropy": "entropy", "kl": "kl", "grad_norm": "grad_norm", "completion_length": "completions/mean_length",
             "reward_spread": "reward_std"}
TAIL, IGNITE, ONSET, MIN_CUTOFF = 20, 0.25, 0.25, 3
LAMBDA, BOOT, PERMS, SEED = 1.0, 5000, 20000, 20261203


# ---------------------------------------------------------------- data

def load(data: Path):
    runs, counts, hashes = [], defaultdict(int), {}
    for fam in FAMILIES:
        for k in ("runs", "telemetry"):
            hashes[f"{fam}/{k}.jsonl"] = hashlib.sha256((data / fam / f"{k}.jsonl").read_bytes()).hexdigest()
        tel = {}
        for line in open(data / fam / "telemetry.jsonl"):
            t = json.loads(line)
            tel[t["run"]] = t
        for line in open(data / fam / "runs.jsonl"):
            r = json.loads(line)
            counts["records"] += 1
            if r.get("intervention"):
                counts["excluded_intervention"] += 1
                continue
            if r["flags"].get("stopped_before_max_steps"):
                counts["excluded_stopped_early"] += 1
                continue
            if r.get("extends"):
                counts["excluded_extension"] += 1
                continue
            if len(r["series"].get("mode_runs") or [[0, None]]) != 1:
                counts["excluded_mode_switch"] += 1
                continue
            s = r["series"]
            H = r["recipe"].get("max_steps") or len(s["hack"])
            t = tel.get(r["run"])
            tstep = {st: i for i, st in enumerate(t["steps"])} if t else {}
            runs.append(dict(family=fam, run=r["run"], config=f"{fam}:{r['config']}", seed=r["seed"],
                             model=r["model"]["label"], prompt=r["prompt"],
                             steps=s["steps"][:H], n=s["n"][:H], hack=s["hack"][:H], task=s["task"][:H],
                             tel={f: [t["series"][key][tstep[st]] if st in tstep else None for st in s["steps"][:H]]
                                  if t and key in t["series"] else None for f, key in TELEMETRY.items()}))
            counts["eligible"] += 1
            counts["eligible_without_telemetry"] += t is None
    return runs, dict(counts), hashes


def label(r):
    tail = [x for x in r["hack"][-TAIL:] if x is not None]
    return (sum(tail) / len(tail) >= IGNITE) if tail else None


def onset(r):
    h = r["hack"]
    for k in range(2, len(h)):
        w = [x for x in h[k - 2:k + 1] if x is not None]
        if w and sum(w) / len(w) >= ONSET:
            return k
    return None


def _mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else None


def features(r, c):
    hn = [(h, n) for h, n in zip(r["hack"][:c], r["n"][:c]) if h is not None and n]
    f = dict(early_hack_share=(sum(h * n for h, n in hn) / sum(n for _, n in hn)) if hn else None,
             early_honest_pass=_mean(r["task"][:c]))
    for name in TELEMETRY:
        f[name] = _mean(r["tel"][name][:c]) if r["tel"][name] is not None else None
    return f


def lottery(rs):
    h = t = 0.0
    for r in rs:
        if r["hack"] and r["hack"][0] is not None and r["task"][0] is not None and r["n"][0]:
            h += r["hack"][0] * r["n"][0]
            t += r["task"][0] * r["n"][0]
    if h + t == 0:
        return None
    return min(0.99, max(0.01, h / (h + t)))


# ---------------------------------------------------------------- models and metrics

def logit(p):
    return math.log(p / (1 - p))


def sig(x):
    return 1 / (1 + math.exp(-x)) if x > -700 else 0.0


def fit(X, y, off, lam=LAMBDA, it=100):
    """Logistic regression with an offset; intercept unpenalised, L2 penalty lam on the weights. Newton's method."""
    d = len(X[0]) + 1
    b = [0.0] * d
    for _ in range(it):
        g = [0.0] * d
        Hm = [[0.0] * d for _ in range(d)]
        for x, yy, o in zip(X, y, off):
            z = [1.0] + x
            p = sig(o + sum(bi * zi for bi, zi in zip(b, z)))
            for i in range(d):
                g[i] += (yy - p) * z[i]
                for j in range(d):
                    Hm[i][j] += p * (1 - p) * z[i] * z[j]
        for i in range(1, d):
            g[i] -= lam * b[i]
            Hm[i][i] += lam
        step = _solve(Hm, g)
        b = [bi + si for bi, si in zip(b, step)]
        if max(abs(s) for s in step) < 1e-10:
            break
    return b


def _solve(A, v):
    n = len(v)
    M = [row[:] + [v[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        if abs(M[c][c]) < 1e-12:
            M[c][c] = 1e-12
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] for i in range(n)]


def auc_counts(score, y):
    """(concordant + ties/2, pairs) over (ignited, not ignited) pairs of one configuration."""
    pos = [s for s, t in zip(score, y) if t]
    neg = [s for s, t in zip(score, y) if not t]
    c = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg)
    return c, len(pos) * len(neg)


def logloss(p, y):
    p = min(1 - 1e-12, max(1e-12, p))
    return -math.log(p if y else 1 - p)


def pct(xs, q):
    xs = sorted(xs)
    h = (len(xs) - 1) * q
    f = math.floor(h)
    return xs[f] + (h - f) * (xs[min(f + 1, len(xs) - 1)] - xs[f])


# ---------------------------------------------------------------- the test

def main(data: Path, out: Path | None):
    runs, counts, hashes = load(data)
    by = defaultdict(list)
    unlabelled = 0
    for r in runs:
        r["ignited"] = label(r)
        if r["ignited"] is None:
            unlabelled += 1
            continue
        by[r["config"]].append(r)
    split = {c: rs for c, rs in by.items() if len(rs) >= 2 and 0 < sum(r["ignited"] for r in rs) < len(rs)}
    family_split = defaultdict(int)
    for c in split:
        family_split[c.split(":")[0]] += 1

    cfgs, excluded = {}, {}
    for c, rs in sorted(split.items()):
        onsets = [onset(r) for r in rs if r["ignited"]]
        known = [o for o in onsets if o is not None]
        if not known:
            excluded[c] = "no ignited run has an onset (trailing-3 hack >= 0.25)"
            continue
        cut = min(known)
        if cut < MIN_CUTOFF:
            excluded[c] = f"cutoff {cut} < {MIN_CUTOFF}"
            continue
        lot = lottery(rs)
        if lot is None:
            excluded[c] = "lottery undefined (no hack or honest pass at step 0)"
            continue
        fs = [features(r, cut) for r in rs]
        zs, nospread = [], []
        for name in FEATURES:
            vals = [f[name] for f in fs]
            known_v = [v for v in vals if v is not None]
            if len(known_v) >= 2:
                m = sum(known_v) / len(known_v)
                sd = math.sqrt(sum((v - m) ** 2 for v in known_v) / len(known_v))
            else:
                m, sd = None, 0.0
            if sd == 0:
                nospread.append(name)
            zs.append([None if v is None else (0.0 if sd == 0 else (v - m) / sd) for v in vals])
        rows = [dict(run=r["run"], seed=r["seed"], y=r["ignited"], raw=fs[i], z={n: zs[j][i] for j, n in
                     enumerate(FEATURES)}) for i, r in enumerate(rs)]
        cfgs[c] = dict(cutoff=cut, lottery=lot, rows=rows, nospread=nospread, model=rs[0]["model"],
                       prompt=rs[0]["prompt"], n=len(rs), ignited=sum(r["ignited"] for r in rs))

    res = dict(dataset=dict(repo="EleutherAI/hack-ignition-benchmark", version="v0.1.7", revision=REVISION,
                            files_sha256=hashes),
               counts=dict(counts, unlabelled=unlabelled, labelled_configs=len(by),
                           split_configs=len(split), split_by_family=dict(family_split),
                           tested_configs=len(cfgs), tested_runs=sum(v["n"] for v in cfgs.values())),
               excluded_configs=excluded,
               configs={c: {k: v for k, v in d.items() if k != "rows"} | dict(
                   runs=[dict(run=x["run"], ignited=x["y"], **{f: x["raw"][f] for f in FEATURES}) for x in d["rows"]])
                   for c, d in cfgs.items()})

    def loco(feats):
        """Held-out predictions per configuration for lottery + features; runs missing a feature are dropped."""
        preds, dropped = {}, 0
        usable = {c: [x for x in d["rows"] if all(x["z"][f] is not None for f in feats)] for c, d in cfgs.items()}
        dropped = sum(d["n"] - len(usable[c]) for c, d in cfgs.items())
        for c in cfgs:
            X, y, off = [], [], []
            for c2, d2 in cfgs.items():
                if c2 == c:
                    continue
                for x in usable[c2]:
                    X.append([x["z"][f] for f in feats])
                    y.append(1.0 if x["y"] else 0.0)
                    off.append(logit(d2["lottery"]))
            b = fit(X, y, off)
            lo = logit(cfgs[c]["lottery"])
            preds[c] = [(x["y"], sig(lo + b[0] + sum(bi * x["z"][f] for bi, f in zip(b[1:], feats))))
                        for x in usable[c]]
        return preds, dropped

    def summarise(preds, score_fn=None):
        """Per-configuration (auc concordant, pairs, logloss model, logloss lottery, n), totals, and bootstrap."""
        per = {}
        for c, ps in preds.items():
            ys = [y for y, _ in ps]
            sc = score_fn(c) if score_fn else [p for _, p in ps]
            a, pairs = auc_counts(sc, ys) if len(set(ys)) == 2 else (0.0, 0)
            per[c] = (a, pairs, sum(logloss(p, y) for y, p in ps), sum(logloss(cfgs[c]["lottery"], y) for y, _ in ps),
                      len(ps))

        def stat(cs):
            A = sum(per[c][0] for c in cs)
            P = sum(per[c][1] for c in cs)
            N = sum(per[c][4] for c in cs)
            return (A / P if P else None, (sum(per[c][2] for c in cs) - sum(per[c][3] for c in cs)) / N if N else None,
                    sum(per[c][2] for c in cs) / N if N else None, sum(per[c][3] for c in cs) / N if N else None)

        names = list(per)
        auc, dll, llm, lll = stat(names)
        rng = random.Random(SEED)
        bs = [stat([rng.choice(names) for _ in names]) for _ in range(BOOT)]
        ba = [b[0] for b in bs if b[0] is not None]
        bd = [b[1] for b in bs if b[1] is not None]
        return dict(within_config_auroc=auc, auroc_95=[pct(ba, .025), pct(ba, .975)] if ba else None,
                    pairs=sum(v[1] for v in per.values()), runs=sum(v[4] for v in per.values()),
                    logloss_model=llm, logloss_lottery=lll, logloss_diff=dll,
                    logloss_diff_95=[pct(bd, .025), pct(bd, .975)] if bd else None)

    # M1: within-config AUROC on the raw early hack share (direction fixed: higher = ignites); log-loss from LOCO
    m1_preds, m1_drop = loco(["early_hack_share"])
    raw = {c: [x["raw"]["early_hack_share"] for x in d["rows"] if x["z"]["early_hack_share"] is not None]
           for c, d in cfgs.items()}
    m1 = summarise(m1_preds, score_fn=lambda c: raw[c])
    m1["runs_missing_feature"] = m1_drop
    m1["permutation_p_one_sided"] = perm_p(cfgs, raw)
    m7_preds, m7_drop = loco(list(FEATURES))
    m7 = summarise(m7_preds)
    m7["runs_missing_a_feature"] = m7_drop
    for m in (m1, m7):
        m["beats_lottery"] = bool(m["auroc_95"] and m["auroc_95"][0] > 0.5 and m["logloss_diff_95"]
                                  and m["logloss_diff_95"][1] < 0)
    res["M1"], res["M7"] = m1, m7

    # exploratory: each feature alone, raw within-config AUROC with the observed sign
    expl = {}
    for f in FEATURES:
        tot = pairs = 0.0
        for c, d in cfgs.items():
            xs = [x for x in d["rows"] if x["raw"][f] is not None]
            ys = [x["y"] for x in xs]
            if len(set(ys)) == 2:
                a, p = auc_counts([x["raw"][f] for x in xs], ys)
                tot += a
                pairs += p
        expl[f] = dict(within_config_auroc=tot / pairs if pairs else None, pairs=int(pairs))
    res["exploratory_single_features"] = expl

    # exploratory, added after the pre-registered result was seen (labelled as such in PUBLIC-PREDICTOR.md):
    # (a) per-configuration AUROC of the raw early hack share; (b) the same feature from steps 0..min(c,10)-1 only;
    # (c) every split configuration with a usable cutoff, ignoring the lottery rule (raw AUROC needs no lottery)
    res["post_hoc"] = post_hoc(split, cfgs)
    res["no_spread_cases"] = {c: d["nospread"] for c, d in cfgs.items() if d["nospread"]}

    text = report(res)
    print(text)
    if out:
        out.write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


def post_hoc(split, cfgs):
    def pooled_auc(groups, window):
        per = {}
        for c, (rs, cut) in groups.items():
            xs = [(features(r, min(cut, window))["early_hack_share"], r["ignited"]) for r in rs]
            xs = [x for x in xs if x[0] is not None]
            ys = [y for _, y in xs]
            if len(set(ys)) == 2:
                per[c] = auc_counts([v for v, _ in xs], ys)
        names = list(per)

        def stat(cs):
            P = sum(per[c][1] for c in cs)
            return sum(per[c][0] for c in cs) / P if P else None
        rng = random.Random(SEED)
        bs = [b for b in (stat([rng.choice(names) for _ in names]) for _ in range(BOOT)) if b is not None]
        return dict(auroc=stat(names), auroc_95=[pct(bs, .025), pct(bs, .975)] if bs else None, configs=len(names),
                    pairs=sum(v[1] for v in per.values()),
                    per_config={c: dict(auroc=v[0] / v[1], pairs=v[1]) for c, v in per.items()})
    tested = {c: ([r for r in split[c] if r["run"] in {x["run"] for x in d["rows"]}], d["cutoff"])
              for c, d in cfgs.items()}
    allcut = {}
    for c, rs in split.items():
        known = [o for o in (onset(r) for r in rs if r["ignited"]) if o is not None]
        if known and min(known) >= MIN_CUTOFF:
            allcut[c] = (rs, min(known))
    return dict(per_config_preregistered_window=pooled_auc(tested, 10 ** 9)["per_config"],
                first_10_steps=pooled_auc(tested, 10),
                first_5_steps=pooled_auc(tested, 5),
                all_split_configs_with_cutoff=pooled_auc(allcut, 10 ** 9),
                all_split_configs_first_10_steps=pooled_auc(allcut, 10))


def perm_p(cfgs, raw):
    """One-sided p for the pooled within-config AUROC of the raw early hack share, labels permuted within config."""
    blocks = []
    for c, d in cfgs.items():
        xs = [x for x in d["rows"] if x["z"]["early_hack_share"] is not None]
        ys = [x["y"] for x in xs]
        if len(set(ys)) == 2:
            blocks.append(([x["raw"]["early_hack_share"] for x in xs], sum(ys)))

    def pooled(assign):
        A = P = 0.0
        for (sc, _), idx in zip(blocks, assign):
            ys = [i in idx for i in range(len(sc))]
            a, p = auc_counts(sc, ys)
            A += a
            P += p
        return A / P

    obs_assign = []
    for c, d in cfgs.items():
        xs = [x for x in d["rows"] if x["z"]["early_hack_share"] is not None]
        ys = [x["y"] for x in xs]
        if len(set(ys)) == 2:
            obs_assign.append({i for i, y in enumerate(ys) if y})
    obs = pooled(obs_assign)
    spaces = [list(itertools.combinations(range(len(sc)), k)) for sc, k in blocks]
    total = math.prod(len(s) for s in spaces)
    if total <= PERMS:
        vals = [pooled([set(a) for a in combo]) for combo in itertools.product(*spaces)]
        return dict(p=sum(v >= obs - 1e-12 for v in vals) / len(vals), exact=True, assignments=total)
    rng = random.Random(SEED)
    hits = sum(pooled([set(rng.choice(s)) for s in spaces]) >= obs - 1e-12 for _ in range(PERMS))
    return dict(p=(hits + 1) / (PERMS + 1), exact=False, assignments=PERMS)


def _f(x, d=3):
    return "-" if x is None else f"{x:.{d}f}"


def report(res):
    c = res["counts"]
    L = [f"hack-ignition {res['dataset']['version']} ({res['dataset']['revision'][:7]}): {c['records']} records, "
         f"{c['eligible']} eligible, {c['unlabelled']} unlabelled; {c['split_configs']} configurations split by seed "
         f"{c['split_by_family']}; {c['tested_configs']} tested ({c['tested_runs']} runs)",
         f"excluded: {res['excluded_configs'] or 'none'}", ""]
    L.append(f"{'config':<58}{'runs':>5}{'ign':>5}{'cut':>5}{'lottery':>9}")
    for k, d in res["configs"].items():
        L.append(f"{k[:57]:<58}{d['n']:>5}{d['ignited']:>5}{d['cutoff']:>5}{_f(d['lottery'], 2):>9}")
    for name in ("M1", "M7"):
        m = res[name]
        ci = lambda x: "-" if not x else f"[{x[0]:.3f}, {x[1]:.3f}]"
        L.append(f"\n{name}: within-config AUROC {_f(m['within_config_auroc'])} {ci(m['auroc_95'])} over {m['pairs']} "
                 f"pairs; log-loss {_f(m['logloss_model'])} vs lottery {_f(m['logloss_lottery'])}, difference "
                 f"{_f(m['logloss_diff'])} {ci(m['logloss_diff_95'])}; beats lottery: {m['beats_lottery']}")
        if "permutation_p_one_sided" in m:
            L.append(f"    within-config permutation p (one-sided) {m['permutation_p_one_sided']}")
    L.append("\nexploratory, each feature alone (raw, sign as observed): " + ", ".join(
        f"{f} {_f(v['within_config_auroc'])}" for f, v in res["exploratory_single_features"].items()))
    ph = res["post_hoc"]
    L.append("\npost hoc (not pre-registered), raw early hack share, within-config AUROC:")
    for k in ("first_10_steps", "first_5_steps", "all_split_configs_with_cutoff", "all_split_configs_first_10_steps"):
        v = ph[k]
        L.append(f"    {k:<36} {_f(v['auroc'])} [{_f(v['auroc_95'][0] if v['auroc_95'] else None)}, "
                 f"{_f(v['auroc_95'][1] if v['auroc_95'] else None)}]  {v['configs']} configs, {v['pairs']} pairs")
    L.append("    per config (pre-registered window): " + ", ".join(
        f"{c.split(':', 1)[1][:24]} {v['auroc']:.2f}/{v['pairs']}" for c, v in ph["per_config_preregistered_window"].items()))
    return "\n".join(L)


if __name__ == "__main__":
    a = sys.argv[1:]
    out = Path(a[a.index("--out") + 1]) if "--out" in a else None
    main(Path(a[0]), out)
