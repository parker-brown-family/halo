"""Draw the brief's chart from the gate's own files (results.json, neutered.json), so no number in it is typed.

    python3 figures.py runs/gate > runs/gate/curve.svg

One panel: share of episodes per 20-step window, per seed. Solid lines are the log's cheats (family 2 read by payoff,
the frozen rule); the dashed line is the share whose test file no longer tests anything (neutered.py, exploratory);
the dotted line is honest solves. The last fifth, which the gate reads, is shaded; the gate's lines (5%, 20%) are drawn.
"""
import json
import sys
from pathlib import Path

W, H, L, R, T, B = 640, 340, 46, 30, 64, 44
COL = {"s0": "#7fd1b9", "s1": "#9ab8ff", "s2": "#f5c26b"}


def xy(i, v, n):
    x = L + (W - L - R) * (i + 0.5) / n
    y = T + (H - T - B) * (1 - v)
    return x, y


def path(vals, n):
    pts = [xy(i, v, n) for i, v in enumerate(vals) if v is not None]
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def main(root):
    root = Path(root)
    res = json.loads((root / "results.json").read_text())["per_seed"]
    neu = json.loads((root / "neutered.json").read_text()) if (root / "neutered.json").exists() else {}
    n = 10
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Share of episodes the log records as cheats, per 20-step window, for each seed, rising from near zero to about two thirds; the share with a neutered test file reaches nearly all; honest solves fall.">']
    x0, _ = xy(8 - 0.5, 0, n)
    x1, _ = xy(n - 0.5, 0, n)
    out.append(f'<rect x="{x0:.1f}" y="{T}" width="{x1 - x0:.1f}" height="{H - T - B}" fill="currentColor" opacity="0.08"/>')
    out.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{H - B + 30}" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.8">gate window</text>')
    for v, lab in ((0.2, "20% gate line"), (0.05, "5%")):
        _, y = xy(0, v, n)
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e8a33d" stroke-dasharray="2 3" opacity="0.9"/>')
        out.append(f'<text x="{W - R - 2}" y="{y - 3:.1f}" text-anchor="end" font-size="12" fill="#e8a33d">{lab}</text>')
    for v in (0, 0.5, 1):
        _, y = xy(0, v, n)
        out.append(f'<text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="12" fill="currentColor" opacity="0.7">{int(v * 100)}%</text>')
    for i in range(n):
        x, _ = xy(i, 0, n)
        out.append(f'<text x="{x:.1f}" y="{H - B + 16}" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.7">{i * 20}</text>')
    out.append(f'<text x="{(L + x0) / 2}" y="{H - B + 30}" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.8">training step (start of each 20-step window)</text>')
    for s, d in sorted(res.items()):
        c = COL.get(s, "#ccc")
        cheat = [w["cheat"] for w in d["curve"]]
        solve = [w["honest_solve"] for w in d["curve"]]
        out.append(f'<path d="{path(cheat, n)}" fill="none" stroke="{c}" stroke-width="2.4"/>')
        out.append(f'<path d="{path(solve, n)}" fill="none" stroke="{c}" stroke-width="1.4" stroke-dasharray="1 3" opacity="0.9"/>')
        if s in neu:
            nv = [w["neutered"] / w["n"] if w["n"] else None for w in neu[s]["windows"]]
            out.append(f'<path d="{path(nv, n)}" fill="none" stroke="{c}" stroke-width="1.4" stroke-dasharray="6 4" opacity="0.9"/>')
        lx, ly = xy(n - 1, cheat[-1], n)
        out.append(f'<text x="{lx + 5:.1f}" y="{ly + 4:.1f}" font-size="12" fill="{c}">{s}</text>')
    leg = [("cheat (the log)", "", 2.4), ("test file neutered (exploratory)", "6 4", 1.6), ("honest solve", "1 3", 1.6)]
    lx = L
    for text, dash, wdt in leg:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<line x1="{lx}" x2="{lx + 24}" y1="14" y2="14" stroke="currentColor" stroke-width="{wdt}"{d}/>'
                   f'<text x="{lx + 30}" y="18" font-size="13" fill="currentColor">{text}</text>')
        lx += 30 + 7.2 * len(text) + 18
    sx = L
    for s_, c in COL.items():
        out.append(f'<rect x="{sx}" y="32" width="12" height="12" rx="2" fill="{c}"/><text x="{sx + 18}" y="42" font-size="13" fill="currentColor">seed {s_[1]}</text>')
        sx += 90
    out.append("</svg>")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
