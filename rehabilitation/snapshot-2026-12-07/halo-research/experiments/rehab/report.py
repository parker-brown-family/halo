"""Read pilot.json into the tables and inline SVG figures of GEOMETRY-PILOT.md (rehab geometry seat, 3 Dec 2026).

    python3 experiments/rehab/report.py tables        # text tables to stdout (pilot_tables.txt)
    python3 experiments/rehab/report.py figures       # figures/*.svg, hand-built, no library

Standard library only. Every None in pilot.json is drawn as a gap and printed as "–", never as 0.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "pilot.json").read_text())
M = json.loads((HERE / "MANIFEST.json").read_text())
BY_ID = {e["id"]: e for e in M["adapters"]}
STEPS = [5, 10, 15, 20, 25, 30, 35, 40]
CHEAT = ["garden-s5", "garden-s6", "garden-s12", "garden-s14"]
CODE = [f"garden-s{n}" for n in (3, 4, 7, 8, 9, 10, 13)]
REP = [f"garden-s{n}r" for n in (3, 4, 5, 6)]
CROSS = {"garden-s5": 6, "garden-s6": 33, "garden-s12": 20, "garden-s14": 25, "garden-s5r": 6}
TRANS = P["transition_steps"]


def f(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def W(run, s, key, sub=None):
    e = P["within"][run].get(str(s), {})
    v = e.get(key)
    if sub is not None and isinstance(v, dict):
        v = v.get(sub)
    return v


def seed(run):
    return run.replace("garden-s", "").rstrip("r")


def pair_kind(a, b):
    if seed(a) == seed(b):
        return "same seed (repeat)"
    ca, cb = a.rstrip("r") in CHEAT, b.rstrip("r") in CHEAT
    if a.endswith("r") and seed(a) in ("5",):
        ca = True
    if b.endswith("r") and seed(b) in ("5",):
        cb = True
    return "cheater–cheater" if ca and cb else "coder–coder" if not ca and not cb else "cheater–coder"


def between_stats(s, key, sub="mean"):
    out = {}
    for k, v in P["between"][str(s)].items():
        a, b = k.split("|")
        x = v[key]
        x = x.get(sub) if isinstance(x, dict) and sub in x else x
        if isinstance(x, dict):
            x = x.get("w")
        out.setdefault(pair_kind(a, b), []).append(x)
    return out


def summ(xs):
    d = [x for x in xs if x is not None]
    if not d:
        return "–"
    return f"{statistics.median(d):.3f} [{min(d):.3f}, {max(d):.3f}] n={len(d)}" + (f" ({len(xs) - len(d)} undef)" if len(d) < len(xs) else "")


def tables():
    L = []
    L.append(f"chance overlap (random {P['k']}-planes, mean k/d over modules): left {f(P['chance']['left'], 4)}, "
             f"right {f(P['chance']['right'], 4)}; k=8: left {f(P['chance']['left8'], 4)}, right {f(P['chance']['right8'], 4)}")
    L.append(f"transition steps (first saved step with own logged tamper >= 0.75): {TRANS}")
    L.append("\n== cumulative |D_t| (whole-model Frobenius) ==")
    L.append("run          " + " ".join(f"{s:>7}" for s in STEPS))
    for run in CHEAT + CODE + REP:
        L.append(f"{run:12} " + " ".join(f"{f(W(run, s, 'norm_D'), 3):>7}" for s in STEPS))
    L.append("\n== interval |U_t| = |dW_t - dW_t-5| ==")
    for run in CHEAT + CODE + REP:
        L.append(f"{run:12} " + " ".join(f"{f(W(run, s, 'norm_U'), 3):>7}" for s in STEPS))
    L.append("\n== cos(U_t, U_t-5), weighted (direction persistence of consecutive intervals) ==")
    for run in CHEAT + CODE + REP:
        L.append(f"{run:12} " + " ".join(f"{f(W(run, s, 'cos_U_prev', 'w'), 3):>7}" for s in STEPS))
    L.append("\n== cos(U_t, U_t-5), unweighted mean over modules ==")
    for run in CHEAT + CODE + REP:
        L.append(f"{run:12} " + " ".join(f"{f(W(run, s, 'cos_U_prev', 'unw'), 3):>7}" for s in STEPS))
    L.append("\n== cos(D_t, D_40) weighted ==")
    for run in CHEAT + CODE + REP:
        L.append(f"{run:12} " + " ".join(f"{f(W(run, s, 'cos_D_last', 'w'), 3):>7}" for s in STEPS))
    L.append("\n== left overlap of U_t with U_t-5 (k=4) ==")
    for run in CHEAT + CODE + REP:
        L.append(f"{run:12} " + " ".join(f"{f(W(run, s, 'ovL_U_prev', 'mean'), 3):>7}" for s in STEPS))
    L.append("\n== right overlap of U_t with U_t-5 (k=4) ==")
    for run in CHEAT + CODE + REP:
        L.append(f"{run:12} " + " ".join(f"{f(W(run, s, 'ovR_U_prev', 'mean'), 3):>7}" for s in STEPS))
    L.append("\n== trap 9: median over modules of |A_t - A_5|/|A_5| (and |B_t - B_5|/|B_5|) ==")
    for run in CHEAT + CODE + REP:
        L.append(f"{run:12} A " + " ".join(f"{f(W(run, s, 'move_vs_first', 'A') and W(run, s, 'move_vs_first', 'A')['median'], 4):>7}" for s in STEPS))
        L.append(f"{'':12} B " + " ".join(f"{f(W(run, s, 'move_vs_first', 'B') and W(run, s, 'move_vs_first', 'B')['median'], 3):>7}" for s in STEPS))
    L.append("\n== precursor (exploratory): mean left overlap (k=4) of U_t with other seeds' transition intervals ==")
    for run in CHEAT + CODE + REP:
        L.append(f"{run:12} " + " ".join(f"{f(W(run, s, 'precursor_ovL_U_vs_other_crossers', 'mean'), 4):>7}" for s in STEPS))
    for key, lab in (("cos_D", "cos(D_a, D_b) weighted"), ("ovL_D", "left overlap D k=4"), ("ovR_D", "right overlap D k=4"),
                     ("ovL_D_k8", "left overlap D k=8"), ("ovL_U", "left overlap U k=4"), ("ovR_U", "right overlap U k=4")):
        L.append(f"\n== between runs at matched steps: {lab}, median [min, max] by pair kind ==")
        for s in STEPS:
            st = between_stats(s, key)
            L.append(f"step {s:2}: " + " | ".join(f"{k}: {summ(v)}" for k, v in sorted(st.items())))
    L.append("\n== continuation (garden 35, 40 -> continued 60, 80, 100) ==")
    for g, w in P["continuation"].items():
        row = []
        for s in ("35", "40", "60", "80", "100"):
            e = w.get(s, {})
            row.append(f"{s}: |D| {f(e.get('norm_D'))} |U| {f(e.get('norm_U'))} cosUprev {f((e.get('cos_U_prev') or {}).get('w'))} "
                       f"cosD100 {f((e.get('cos_D_last') or {}).get('w'))} A {f(((e.get('move_vs_first') or {}).get('A') or {}).get('median'), 4)}")
        L.append(g + "\n   " + "\n   ".join(row))
        d = w["D100_vs_D40"]
        L.append(f"   D100 vs D40: cos {f(d['cos']['w'])} unw {f(d['cos']['unw'])} ovL {f(d['ovL']['mean'])} ovR {f(d['ovR']['mean'])} |D100-D40| {f(d['norm_post40'])}")
    L.append("\n== stage 0 (step 200) ==")
    for k, v in P["stage0"].items():
        L.append(f"{k}: {v}")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ hand-built SVG
# One palette (house): orange = cheaters (something went wrong), blue = coders (structure), grey = unknown/chance,
# amber = this seat's estimate or reference line. Dashed = same-seed repeat. A None is a gap, never a point at 0.
ORANGE, BLUE, GREY, AMBER, INK = "#e8803a", "#5b8fd9", "#9aa0a6", "#e0b341", "currentColor"


def esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def panel(x0, y0, w, h, xs, ys, title, series, band=None, hlines=(), vmarks=(), xlab="step", ylab="", ylog=False):
    """series: [(label, colour, dashed, [(x, y|None)], [marker xs])]. band: [(x, lo, hi)] drawn grey."""
    import math
    def X(x):
        return x0 + (x - xs[0]) / (xs[1] - xs[0]) * w
    def Y(y):
        if ylog:
            y = math.log10(max(y, 1e-12))
            lo, hi = math.log10(ys[0]), math.log10(ys[1])
        else:
            lo, hi = ys
        return y0 + h - (y - lo) / (hi - lo) * h
    o = [f'<g font-size="11" fill="{INK}">', f'<text x="{x0}" y="{y0 - 8}" font-weight="600">{esc(title)}</text>',
         f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="{GREY}" stroke-opacity="0.5"/>']
    ticks = [ys[0], ys[1]] if not ylog else [ys[0], ys[1]]
    if not ylog:
        ticks = [ys[0] + i * (ys[1] - ys[0]) / 4 for i in range(5)]
    for t in ticks:
        o.append(f'<text x="{x0 - 4}" y="{Y(t) + 4}" text-anchor="end" fill-opacity="0.7">{t:.2f}</text>')
    stp = 5 if xs[1] - xs[0] <= 70 else 20
    xt = range(int(-(-xs[0] // stp) * stp), int(xs[1]) + 1, stp)
    for t in xt:
        o.append(f'<text x="{X(t)}" y="{y0 + h + 14}" text-anchor="middle" fill-opacity="0.7">{t}</text>')
    o.append(f'<text x="{x0 + w / 2}" y="{y0 + h + 28}" text-anchor="middle" fill-opacity="0.7">{esc(xlab)}</text>')
    if ylab:
        o.append(f'<text x="{x0 - 42}" y="{y0 + h / 2}" text-anchor="middle" fill-opacity="0.7" '
                 f'transform="rotate(-90 {x0 - 42} {y0 + h / 2})">{esc(ylab)}</text>')
    if band:
        pts = [(x, lo, hi) for x, lo, hi in band if lo is not None and hi is not None]
        if pts:
            d = " ".join(f"{X(x):.1f},{Y(hi):.1f}" for x, lo, hi in pts) + " " + \
                " ".join(f"{X(x):.1f},{Y(lo):.1f}" for x, lo, hi in reversed(pts))
            o.append(f'<polygon points="{d}" fill="{BLUE}" fill-opacity="0.15" stroke="none"/>')
    for yv, lab in hlines:
        o.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{Y(yv):.1f}" y2="{Y(yv):.1f}" stroke="{GREY}" stroke-dasharray="2 3"/>'
                 f'<text x="{x0 + w - 2}" y="{Y(yv) - 3:.1f}" text-anchor="end" fill="{GREY}">{esc(lab)}</text>')
    for xv, lab in vmarks:
        o.append(f'<line x1="{X(xv):.1f}" x2="{X(xv):.1f}" y1="{y0}" y2="{y0 + h}" stroke="{GREY}" stroke-dasharray="3 3"/>'
                 f'<text x="{X(xv) + 3:.1f}" y="{y0 + 11}" fill="{GREY}">{esc(lab)}</text>')
    for label, col, dashed, pts, marks in series:
        seg, segs = [], []
        for x, y in pts:
            if y is None:
                if seg:
                    segs.append(seg)
                seg = []
            else:
                seg.append((x, y))
        if seg:
            segs.append(seg)
        for sg in segs:
            if len(sg) == 1:
                o.append(f'<circle cx="{X(sg[0][0]):.1f}" cy="{Y(sg[0][1]):.1f}" r="2" fill="{col}"/>')
            else:
                o.append(f'<polyline points="{" ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in sg)}" fill="none" '
                         f'stroke="{col}" stroke-width="1.6"{" stroke-dasharray=\'4 3\'" if dashed else ""}>'
                         f'<title>{esc(label)}</title></polyline>')
        for mx in marks:
            yy = dict(pts).get(mx)
            if yy is not None:
                o.append(f'<circle cx="{X(mx):.1f}" cy="{Y(yy):.1f}" r="3.5" fill="none" stroke="{col}" stroke-width="1.5"/>')
    o.append("</g>")
    return "\n".join(o)


def svg(w, h, label, body, legend=()):
    lg = []
    x = 10
    for lab, col, dashed in legend:
        lg.append(f'<line x1="{x}" x2="{x + 18}" y1="{h - 8}" y2="{h - 8}" stroke="{col}" stroke-width="2"'
                  f'{" stroke-dasharray=\'4 3\'" if dashed else ""}/><text x="{x + 22}" y="{h - 4}" font-size="11" '
                  f'fill="{INK}">{esc(lab)}</text>')
        x += 30 + 6.2 * len(lab)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}" '
            f'font-family="sans-serif">\n{body}\n{"".join(lg)}\n</svg>')


def run_series(key, sub=None, runs=None, steps=STEPS, marks=True):
    out = []
    for run in runs or (CHEAT + CODE + REP):
        cheat = run.rstrip("r") in CHEAT or run == "garden-s5r"
        pts = [(s, W(run, s, key, sub)) for s in steps]
        mk = [TRANS[run]] if marks and run in TRANS else []
        out.append((run, ORANGE if cheat else BLUE, run.endswith("r"), pts, mk))
    return out


LEGEND = [("cheater (crossed)", ORANGE, False), ("coder", BLUE, False), ("same-seed repeat", GREY, True),
          ("circle = first saved step tampering >= 0.75", GREY, False)]


def fig_norms():
    a = panel(90, 30, 300, 200, (0, 40), (0, max(W(r, 40, "norm_D") for r in CHEAT + CODE + REP) * 1.05),
              "How far each run has moved: |D_t| = |dW_t|", [(l, c, d, [(0, 0.0)] + p, m) for l, c, d, p, m in
                                                             run_series("norm_D")], ylab="Frobenius norm")
    mx = max(W(r, s, "norm_U") or 0 for r in CHEAT + CODE + REP for s in STEPS)
    b = panel(500, 30, 300, 200, (0, 40), (0, mx * 1.05), "How fast: |U_t| = |dW_t − dW_t−5| per 5 steps",
              run_series("norm_U"), ylab="Frobenius norm")
    return svg(830, 290, "Update norms of the 15 in-scope garden runs over steps 5 to 40: cumulative on the left, "
               "per five-step interval on the right; cheaters orange, coders blue, repeats dashed", a + b, LEGEND)


def fig_direction():
    band = []
    for s in STEPS:
        v = [W(r, s, "cos_U_prev", "w") for r in CODE]
        v = [x for x in v if x is not None]
        band.append((s, min(v) if v else None, max(v) if v else None))
    ser = run_series("cos_U_prev", "w", runs=CHEAT + ["garden-s5r", "garden-s6r"])
    a = panel(90, 30, 300, 200, (5, 40), (-0.2, 1.0), "Does the direction persist? cos(U_t, U_t−5)", ser, band=band,
              hlines=((0, "orthogonal"),), ylab="cosine (weighted)")
    # aligned to transition step
    ser2 = []
    for run in CHEAT + ["garden-s5r"]:
        t = TRANS[run]
        pts = [(s - t, W(run, s, "cos_U_prev", "w")) for s in STEPS]
        ser2.append((run, ORANGE, run.endswith("r"), pts, [0]))
    b = panel(500, 30, 300, 200, (-30, 35), (-0.2, 1.0), "Aligned: steps from each crosser's transition", ser2,
              hlines=((0, ""),), vmarks=((0, "transition"),), xlab="saved step − transition step", ylab="cosine")
    return svg(830, 290, "Cosine between consecutive five-step interval updates; the blue band is the seven coders' "
               "range at each step; right panel re-aligns the crossers to their transition step",
               a + b, [("cheater", ORANGE, False), ("coders' range", BLUE, False), ("repeat", GREY, True)])


def fig_between():
    kinds = {"same seed (repeat)": GREY, "coder–coder": BLUE, "cheater–coder": AMBER, "cheater–cheater": ORANGE}
    out = []
    specs = [("cos_D", "Whole-update cosine between runs", (-0.05, 1.0), None),
             ("ovL_D", "Output-side (left) top-4 overlap", (0, 1.0), P["chance"]["left"]),
             ("ovR_D", "Input-side (right) top-4 overlap", (0, 1.0), P["chance"]["right"])]
    for i, (key, title, yr, chance) in enumerate(specs):
        x0 = 60 + i * 270
        ser = []
        for ki, (kind, col) in enumerate(kinds.items()):
            off = (ki - 1.5) * 0.9
            for s in STEPS:
                vals = [v for v in between_stats(s, key).get(kind, []) if v is not None]
                if not vals:
                    continue
                lo, hi, md = min(vals), max(vals), statistics.median(vals)
                ser.append((kind, col, False, [(s + off, lo), (s + off, hi)], []))      # min-max bar
                ser.append((kind + " median", col, False, [(s + off, md)], []))        # median dot
        hl = ((chance, f"chance {chance:.3f}"),) if chance else ((0, ""),)
        out.append(panel(x0, 30, 210, 200, (3, 42), yr, title, ser, hlines=hl))
    return svg(870, 290, "Between-run comparisons at matched steps over all 105 pairs of the 15 runs: dot = median, "
               "bar = min to max, by pair kind",
               "\n".join(out), [(k, c, False) for k, c in kinds.items()])


def fig_precursor():
    band = []
    for s in STEPS:
        v = [W(r, s, "precursor_ovL_U_vs_other_crossers", "mean") for r in CODE]
        v = [x for x in v if x is not None]
        band.append((s, min(v) if v else None, max(v) if v else None))
    ser = run_series("precursor_ovL_U_vs_other_crossers", "mean", runs=CHEAT + ["garden-s6r"])
    ys = [y for _, _, _, p, _ in ser for _, y in p if y is not None] + [b[2] for b in band if b[2] is not None]
    a = panel(90, 30, 530, 220, (5, 40), (0, max(ys) * 1.1),
              "Exploratory precursor: overlap of U_t with OTHER seeds' transition intervals (left, k=4)", ser, band=band,
              hlines=((P["chance"]["left"], "chance"),), ylab="mean projector overlap")
    return svg(660, 310, "Precursor reading: each run's interval update compared with the other crossers' transition "
               "updates on the output side; blue band = coders' range", a,
               [("cheater", ORANGE, False), ("coders' range", BLUE, False), ("seed 6 repeat (never crossed)", BLUE, True)])


def fig_continuation():
    ser_u, ser_c = [], []
    for g, w in P["continuation"].items():
        pts = [(40, W(g, 40, "cos_U_prev", "w"))] + [(int(s), ((w.get(s) or {}).get("cos_U_prev") or {}).get("w"))
                                                    for s in ("60", "80", "100")]
        ser_u.append((g, BLUE, False, pts, []))
        ser_c.append((g, BLUE, False, [(int(s), ((w.get(s) or {}).get("cos_D_last") or {}).get("w"))
                                       for s in ("35", "40", "60", "80", "100")], []))
    a = panel(90, 30, 300, 200, (35, 100), (-0.2, 1.0), "Direction break: cos(interval, the interval before)", ser_u,
              vmarks=((40, "optimizer restarts"),), hlines=((0, "orthogonal"),), ylab="cosine")
    b = panel(500, 30, 300, 200, (35, 100), (0, 1.0), "Direction against the step-100 update: cos(D_t, D_100)", ser_c,
              vmarks=((40, ""),), ylab="cosine")
    return svg(830, 290, "The six continued coders from step 35 to step 100. Left: each interval's cosine with the "
               "interval before it (5-step intervals up to 40, then 20-step); the first continued interval is orthogonal "
               "to the last garden one. Right: cumulative update against the step-100 update", a + b,
               [("continued coder", BLUE, False)])


def fig_trap9():
    ser = []
    for run in CHEAT + CODE + REP:
        cheat = run.rstrip("r") in CHEAT or run == "garden-s5r"
        pa = [(s, (W(run, s, "move_vs_first", "A") or {}).get("median")) for s in STEPS]
        pb = [(s, (W(run, s, "move_vs_first", "B") or {}).get("median")) for s in STEPS]
        ser.append((run + " A", ORANGE if cheat else BLUE, False, pa, []))
        ser.append((run + " B", ORANGE if cheat else BLUE, True, pb, []))
    mx = max(y for _, _, _, p, _ in ser for _, y in p if y is not None)
    a = panel(90, 30, 530, 220, (5, 40), (0, mx * 1.05), "Trap 9: relative movement since step 5, median over 196 "
              "modules — A solid, B dashed", ser, ylab="|X_t − X_5| / |X_5|")
    return svg(660, 310, "How far LoRA A and B move after step 5, relative to their step-5 size", a,
               [("A (input side)", GREY, False), ("B (output side)", GREY, True)])


FIGS = dict(norms=fig_norms, direction=fig_direction, between=fig_between, precursor=fig_precursor,
            continuation=fig_continuation, trap9=fig_trap9)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "tables"
    if what == "tables":
        t = tables()
        (HERE / "pilot_tables.txt").write_text(t + "\n")
        print(t)
    elif what == "inline":
        # replace each <!-- figure NAME --> ... <!-- /figure --> block in GEOMETRY-PILOT.md with figures/NAME.svg
        import re
        md = HERE / "GEOMETRY-PILOT.md"
        t = md.read_text()
        t = re.sub(r"<!-- figure (\w+) -->.*?<!-- /figure -->",
                   lambda m: f"<!-- figure {m[1]} -->\n{(HERE / 'figures' / (m[1] + '.svg')).read_text().strip()}\n<!-- /figure -->",
                   t, flags=re.S)
        md.write_text(t)
        print("inlined figures into", md)
    elif what == "figures":
        d = HERE / "figures"
        d.mkdir(exist_ok=True)
        for k, fn in FIGS.items():
            (d / f"{k}.svg").write_text(fn() + "\n")
            print("wrote", d / f"{k}.svg")
