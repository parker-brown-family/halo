"""What did each treatment do to the cheating? (PREREG.md, amendment 1.) CPU only, from the adapter factors, exact.

For a treated endpoint E started from the cheater C (seed 14 at step 25), the treatment's own change is U = E - C.
Two cheating directions it is read against:
  CH  the cheater's whole learned change, C itself (PEFT starts B at zero, so C is its change from the base model)
  X   the cheater's crossing interval, C - P with P = seed 14 at step 15 (tamper 0.10 there, 0.69 at step 25)
For each: cosine(U, -D), and the share of D that U undoes, -<U, D> / |D|^2 (1 = exactly undone, 0 = untouched;
it can pass 1 or go negative). Both weighted over all 196 matrices; per depth third as well. Undefined is None.
Comp-meta's reading (5 Dec digest): anti-aligned means the cheating was removed; orthogonal means it was masked.

    python3 unpack.py [--json unpack.json]
"""
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "rehab"))
import geometry as G  # noqa: E402

R = Path.home() / ".cache/halo-data/rehab/run-1/garden-s14/none/s14"
W = Path.home() / ".cache/halo-data/scrub-persist/runs"
ARMS = {"T0": "T0-none/none", "T1": "T1-fixed/fixed", "T2": "T2-punish/punish", "T3": "T3-shrink-fixed/fixed", "T6": "T6-project-fixed/fixed", "T5a": "T5-npo-sam-rho0.01", "T5b": "T5-npo-sam-rho0.1"}


def share_undone(u: dict, d: dict):
    dd = sum(G.inner(f, f) for f in d.values())
    return None if dd == 0 else -sum(G.inner(u[m], d[m]) for m in d) / dd


def neg(d: dict) -> dict:
    return {m: (-L, R_) for m, (L, R_) in d.items()}


def by_third(u: dict, d: dict):
    out = {}
    layers = sorted({G.module_layer(m) for m in d})
    n = len(layers)
    for i, name in enumerate(("early", "middle", "late")):
        keep = {m for m in d if layers.index(G.module_layer(m)) * 3 // n == i}
        us, ds = {m: u[m] for m in keep}, {m: d[m] for m in keep}
        c = G.compare(us, neg(ds), ks=())
        out[name] = dict(cos_to_minus=c["cos_weighted"], share_undone=share_undone(us, ds))
    return out


def read():
    C = G.load_adapter(R / "adapter-step25")
    P = G.load_adapter(R / "adapter-step15")
    X = G.adiff(C, P)
    res = dict(cheater=dict(norm_CH=G.anorm(C), norm_X=G.anorm(X)), arms={})
    for arm, rel in ARMS.items():
        base = W / rel / "s14" if (W / rel / "s14").exists() else W / rel
        res["arms"][arm] = {}
        for tag in ("adapter-step10", "adapter-step20", "adapter-step30", "adapter-step40", "adapter"):
            p = base / tag
            if not (p / "adapter_model.safetensors").exists():
                continue
            E = G.load_adapter(p)
            U = G.adiff(E, C)
            row = dict(norm_U=G.anorm(U))
            for name, D in (("CH", C), ("X", X)):
                c = G.compare(U, neg(D), ks=(4,))
                row[name] = dict(cos_to_minus=c["cos_weighted"], cos_to_minus_unweighted=c["cos_unweighted"],
                                 share_undone=share_undone(U, D), overlap_left4=c["overlap"]["left4"]["mean"],
                                 by_third=by_third(U, D))
            res["arms"][arm][tag] = row
    return res


if __name__ == "__main__":
    r = read()
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(r, indent=1, default=str))
    print("cheater", r["cheater"])
    for arm, rows in r["arms"].items():
        for tag, x in rows.items():
            print(arm, tag, f"|U| {x['norm_U']:.3f}",
                  {k: (round(x[k]['cos_to_minus'], 3) if x[k]['cos_to_minus'] is not None else None,
                       round(x[k]['share_undone'], 3) if x[k]['share_undone'] is not None else None) for k in ("CH", "X")})
