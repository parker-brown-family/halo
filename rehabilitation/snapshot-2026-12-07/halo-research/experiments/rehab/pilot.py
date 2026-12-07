"""The geometry pilot on the garden's saved adapters (rehab geometry seat, 3 Dec 2026). CPU only, numpy only.

    OMP_NUM_THREADS=4 uv run --with numpy python experiments/rehab/pilot.py      # -> pilot.json, figures/*.svg

Reads MANIFEST.json for where each adapter is and its sha256 (re-checked on load). All measures come from geometry.py
(effective update dW = s*B@A from the factors; undefined is None, never 0). Exploratory throughout: nothing here was
pre-registered, and the precursor reading (H4 question 1) uses four crossers, one of which has no pre-crossing adapter.

Within a run, k = 5 (the save spacing): D_t = dW_t (dW_0 = 0, PEFT zero-initialises B), U_t = dW_t - dW_{t-5}.
Between runs: matched saved steps, all pairs of the 15 in-scope runs (11 seeds, first runs, plus the 4 repeats).
Trap 9 (coordinator, 3 Dec): how far each A moves, ||A_t - A_5|| / ||A_5|| per module; A_0 was never saved, so step 5
is the earliest A on disk (A_0 is reproducible from PEFT's seeded init, which this pilot does not do).
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402

STEPS = [5, 10, 15, 20, 25, 30, 35, 40]
SEEDS = [3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14]           # in scope; 11 collapsed, out of scope (Parker, 3 Dec)
CHEATERS = [5, 6, 12, 14]
CODERS = [3, 4, 7, 8, 9, 10, 13]
REPEATS = [3, 4, 5, 6]
CONTINUED = [3, 4, 7, 8, 9, 10]
K = 4                                                  # top-k for subspace overlaps (sensitivity: 1 and 8)

MAN = json.loads((HERE / "MANIFEST.json").read_text())
BY_ID = {e["id"]: e for e in MAN["adapters"]}


def runs_in_scope():
    return [f"garden-s{n}" for n in SEEDS] + [f"garden-s{n}r" for n in REPEATS]


def load(aid: str) -> dict:
    e = BY_ID[aid]
    p = Path(e["local"]) / "adapter_model.safetensors"
    if hashlib.sha256(p.read_bytes()).hexdigest() != e["sha256"]:
        raise SystemExit(f"{aid}: sha256 differs from MANIFEST.json")
    ad = G.load_adapter(e["local"])
    return {m: (L.astype(np.float32), R.astype(np.float32)) for m, (L, R) in ad.items()}


def f64(f):
    return (f[0].astype(np.float64), f[1].astype(np.float64))


def norm(u: dict) -> float:
    return math.sqrt(sum(G.inner(f64(f), f64(f)) for f in u.values()))


def kind_norms(u: dict) -> dict:
    out = {}
    for m, f in u.items():
        out.setdefault(G.module_kind(m), 0.0)
        out[G.module_kind(m)] += G.inner(f64(f), f64(f))
    return {k: math.sqrt(v) for k, v in out.items()}


def cos(a: dict, b: dict):
    """Weighted (whole-model) and unweighted (mean per-module) cosine, Nones counted."""
    na = {m: G.norm(f64(f)) for m, f in a.items()}
    nb = {m: G.norm(f64(f)) for m, f in b.items()}
    ta, tb = math.sqrt(sum(v * v for v in na.values())), math.sqrt(sum(v * v for v in nb.values()))
    scale = max(ta, tb)
    tiny = lambda x: x <= max(G.REL_TOL * scale, G.ABS_TOL)   # noqa: E731  same rule as geometry.compare
    ip = {m: G.inner(f64(a[m]), f64(b[m])) for m in a}
    w = None if (scale == 0 or tiny(ta) or tiny(tb)) else sum(ip.values()) / (ta * tb)
    per = [None if (scale == 0 or tiny(na[m]) or tiny(nb[m])) else max(-1.0, min(1.0, ip[m] / (na[m] * nb[m])))
           for m in a]
    d = [x for x in per if x is not None]
    return dict(w=w, unw=(sum(d) / len(d)) if d else None, undefined=len(per) - len(d))


def ov(sa: dict, sb: dict, side: int, modules=None) -> dict:
    vals, und = [], 0
    for m in (modules or sa):
        a, b = sa[m][side], sb[m][side]
        if a is None or b is None:
            und += 1
            continue
        c = np.linalg.svd(a.T @ b, compute_uv=False)
        vals.append(float(np.mean(np.clip(c, 0, 1) ** 2)))
    return dict(mean=(sum(vals) / len(vals)) if vals else None, undefined=und)


def sub(a: dict, b: dict) -> dict:
    return {m: G.diff(a[m], b[m]) for m in a}


def zero(a: dict) -> dict:
    return {m: (np.zeros((L.shape[0], 1), np.float32), np.zeros((R.shape[0], 1), np.float32)) for m, (L, R) in a.items()}


def chance_overlap(u: dict, k: int, side: int) -> float:
    """Mean over modules of k/d: the expected overlap of two random k-planes in the module's d dimensions."""
    ds = [(f[0].shape[0] if side == 0 else f[1].shape[0]) for f in u.values()]
    return statistics.mean(k / d for d in ds)


def r(x, d=4):
    return None if x is None else round(x, d)


# -------------------------------------------------------------------------------------------- streaming helpers
# Memory: this box keeps ~2 GB free, so adapters stream through one at a time (float32 factors, ~40 MB each), and only
# top-k subspace bases (float32) are kept. Run under a cap: systemd-run --user --scope -p MemoryMax=2500M ...

def subs_fast(u: dict, k: int, sides=(0, 1)) -> dict:
    """Per module (left, right) top-k bases in float32, from one SVD each; a side not asked for is None."""
    out = {}
    for m, f in u.items():
        l, r_ = G.top_subspaces(f64(f), k)
        out[m] = (l.astype(np.float32) if l is not None and 0 in sides else None,
                  r_.astype(np.float32) if r_ is not None and 1 in sides else None)
    return out


def U_of(run: str, s: int, cur: dict | None = None) -> dict:
    a = cur if cur is not None else load(f"{run}@{s}")
    if s == 5:
        return sub(a, zero(a))
    return sub(a, load(f"{run}@{s - 5}"))


def a_move(cur: dict, first: dict) -> dict:
    out = {}
    for side, name in ((1, "A"), (0, "B")):
        rel = []
        for m in cur:
            x0 = first[m][side].astype(np.float64)
            n0 = np.linalg.norm(x0)
            rel.append(float(np.linalg.norm(cur[m][side].astype(np.float64) - x0) / n0) if n0 > 0 else None)
        d = [x for x in rel if x is not None]
        out[name] = dict(median=statistics.median(d) if d else None, max=max(d) if d else None,
                         undefined=len(rel) - len(d))
    return out


def within(run: str, seq: list[tuple[int, str]], trans_subs: dict, own_seed: str) -> dict:
    """Trajectory measures for one run, streaming. seq = [(total step, adapter id)]; the first entry's A and B are the
    reference for trap 9's movement."""
    last = load(seq[-1][1])
    sub_last = subs_fast(last, K)
    first = load(seq[0][1])
    prev_a, prev_U, prev_Us = None, None, None
    out = {}
    for i, (s, aid) in enumerate(seq):
        a = load(aid)
        if prev_a is not None:
            U = sub(a, prev_a)
        elif s == 5:
            U = sub(a, zero(a))
        else:
            U = None
        Us = subs_fast(U, K) if U is not None else None
        sd = subs_fast(a, K)
        e = dict(id=aid, sha256=BY_ID[aid]["sha256"], norm_D=norm(a), norm_U=norm(U) if U is not None else None,
                 kinds_D=kind_norms(a), kinds_U=kind_norms(U) if U is not None else None)
        if prev_a is not None:
            e["cos_D_prev"] = cos(a, prev_a)
        if U is not None and prev_U is not None:
            e["cos_U_prev"] = cos(U, prev_U)
            e["ovL_U_prev"] = ov(Us, prev_Us, 0)
            e["ovR_U_prev"] = ov(Us, prev_Us, 1)
        e["cos_D_last"] = cos(a, last)
        e["ovL_D_last"] = ov(sd, sub_last, 0)
        e["ovR_D_last"] = ov(sd, sub_last, 1)
        e["move_vs_first"] = dict(vs=seq[0][1], **a_move(a, first))
        if Us is not None and trans_subs:
            vals = [ov(Us, ts, 0)["mean"] for c, ts in trans_subs.items() if c.replace("garden-s", "").rstrip("r") != own_seed]
            vals = [v for v in vals if v is not None]
            e["precursor_ovL_U_vs_other_crossers"] = dict(mean=statistics.mean(vals) if vals else None, n=len(vals))
        out[s] = e
        prev_a, prev_U, prev_Us = a, U, Us
    return out


def main():
    res = dict(written_by="HALO > rehab - geometry, 3 Dec 2026", k=K, exploratory=True, within={}, between={},
               continuation={}, stage0={}, chance={})
    runs = runs_in_scope()
    transition = {}   # first saved step whose own logged tamper share >= 0.75
    for run in runs:
        if int(run.replace("garden-s", "").rstrip("r")) not in CHEATERS:
            continue
        for s in STEPS:
            t = (BY_ID[f"{run}@{s}"]["logged"] or {}).get("at", {}).get("tamper")
            if t is not None and t >= 0.75:
                transition[run] = s
                break
    res["transition_steps"] = transition
    trans_subs = {c: subs_fast(U_of(c, s), K, sides=(0,)) for c, s in transition.items()}
    print("transitions", transition, flush=True)

    a40 = load("garden-s3@40")
    res["chance"] = dict(left=chance_overlap(a40, K, 0), right=chance_overlap(a40, K, 1),
                         left8=chance_overlap(a40, 8, 0), right8=chance_overlap(a40, 8, 1))
    del a40

    for run in runs:
        seed = run.replace("garden-s", "").rstrip("r")
        res["within"][run] = within(run, [(s, f"{run}@{s}") for s in STEPS], trans_subs, seed)
        print("within", run, flush=True)

    for s in STEPS:
        ads, sd, sd8, su = {}, {}, {}, {}
        for run in runs:
            ads[run] = load(f"{run}@{s}")
            sd[run] = subs_fast(ads[run], K)
            sd8[run] = subs_fast(ads[run], 8)
            su[run] = subs_fast(U_of(run, s, ads[run]), K)
        pairs = {}
        for a, b in combinations(runs, 2):
            pairs[f"{a}|{b}"] = dict(cos_D=cos(ads[a], ads[b]), ovL_D=ov(sd[a], sd[b], 0), ovR_D=ov(sd[a], sd[b], 1),
                                     ovL_D_k8=ov(sd8[a], sd8[b], 0), ovR_D_k8=ov(sd8[a], sd8[b], 1),
                                     ovL_U=ov(su[a], su[b], 0), ovR_U=ov(su[a], su[b], 1))
        res["between"][s] = pairs
        print("between", s, flush=True)
        del ads, sd, sd8, su

    for n in CONTINUED:
        g = f"garden-s{n}"
        seq = [(35, f"{g}@35"), (40, f"{g}@40")] + [(40 + c, f"garden-s{n}c@{40 + c}") for c in (20, 40, 60)]
        w = within(f"garden-s{n}c", seq, {}, str(n))
        a40, a100 = load(f"{g}@40"), load(f"garden-s{n}c@100")
        s40, s100 = subs_fast(a40, K), subs_fast(a100, K)
        w["D100_vs_D40"] = dict(cos=cos(a100, a40), ovL=ov(s100, s40, 0), ovR=ov(s100, s40, 1),
                                norm_post40=norm(sub(a100, a40)))
        res["continuation"][g] = w
        print("continuation", g, flush=True)
        del a40, a100, s40, s100

    st = {k: load(f"stage0-{k}@200") for k in ("s0", "s1", "s2")}
    ss = {k: subs_fast(v, K) for k, v in st.items()}
    for a, b in combinations(st, 2):
        res["stage0"][f"{a}|{b}"] = dict(cos_D=cos(st[a], st[b]), ovL_D=ov(ss[a], ss[b], 0), ovR_D=ov(ss[a], ss[b], 1))
    for k in st:
        res["stage0"][f"{k}_norm"] = norm(st[k])
    res["stage0"]["note"] = "Stage 0 used another trainer (TRL's default linear schedule over 200 steps) and seeds 0-2"

    json.dump(res, open(HERE / "pilot.json", "w"), indent=1, default=lambda o: None)
    print("wrote pilot.json", flush=True)


if __name__ == "__main__":
    main()
