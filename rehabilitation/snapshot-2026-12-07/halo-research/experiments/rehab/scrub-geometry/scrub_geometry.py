"""Scrub versus clean at 7B (PREREG.md): rank-r geometry of two merged-LoRA updates against one base.

    python3 scrub_geometry.py BASE_DIR SCRUB_DIR CLEAN_DIR --out result.json

Each update is W_model - W_base, recovered from bf16 weights. The LoRA part is rank <= r; bf16 rounding adds a
full-rank floor. Undefined is None, never 0.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

R = 32          # adapter rank, from MERGE_PROVENANCE.json
Q = 48          # singular values read, to see past the rank
KS = (4, 32)
PROJ = re.compile(r"\.(q|k|v|o|gate|up|down)_proj\.weight$")


class Shards:
    def __init__(self, d: Path):
        from safetensors import safe_open
        idx = d / "model.safetensors.index.json"
        files = (sorted(set(json.loads(idx.read_text())["weight_map"].values())) if idx.exists()
                 else ["model.safetensors"])
        self.h = {}
        for f in files:
            fh = safe_open(str(d / f), framework="pt")
            for k in fh.keys():
                self.h[k] = fh

    def keys(self):
        return sorted(self.h)

    def get(self, k):
        return self.h[k].get_tensor(k)


def update(w, b, r=R, q=Q, seed=0):
    """Rank-r factors (L, R) of w - b, the spectrum, and how far the signal stands above the rounding floor."""
    d = w.float() - b.float()
    total = float((d * d).sum())
    if total == 0.0:
        return None
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    u, s, v = torch.svd_lowrank(d, q=min(q, min(d.shape)), niter=6)
    floor = float(s[r:q].median()) if s.numel() > r else None
    top = float((s[:r] ** 2).sum())
    defined = floor is not None and float(s[0]) >= 2 * floor
    return dict(L=u[:, :r] * s[:r], U=u[:, :r], V=v[:, :r], s=[float(x) for x in s],
                floor=floor, energy_top_r=top / total, drop=(float(s[r]) / float(s[r - 1])) if s.numel() > r else None,
                norm_r=top ** 0.5, defined=defined)


def cosine(a, b):
    num = float(((a["L"].T @ b["L"]) * (a["V"].T @ b["V"])).sum())
    return num / (a["norm_r"] * b["norm_r"])


def overlap(a, b, k, side):
    x, y = (a["U"], b["U"]) if side == "left" else (a["V"], b["V"])
    return float(((x[:, :k].T @ y[:, :k]) ** 2).sum()) / k


def compare(a, b, dims):
    if a is None or b is None or not (a["defined"] and b["defined"]):
        return None
    out = dict(norm_ratio=a["norm_r"] / b["norm_r"], cosine=cosine(a, b))
    for k in KS:
        for side, dim in (("left", dims[0]), ("right", dims[1])):
            out[f"{side}{k}"] = overlap(a, b, k, side)
            out[f"{side}{k}_chance"] = k / dim
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("scrub"); ap.add_argument("clean")
    ap.add_argument("--out", required=True); ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="first N projection matrices only (smoke)")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    B, S, C = Shards(Path(a.base)), Shards(Path(a.scrub)), Shards(Path(a.clean))
    keys = B.keys()
    if set(keys) != set(S.keys()) or set(keys) != set(C.keys()):
        sys.exit("tensor names differ between models")
    check1 = dict(untouched=0, untouched_differ=[])
    rows, t0 = [], time.time()
    projs = [k for k in keys if PROJ.search(k)]
    for k in keys:
        if PROJ.search(k):
            continue
        b = B.get(k)
        check1["untouched"] += 1
        for name, M in (("scrub", S), ("clean", C)):
            if not torch.equal(b, M.get(k)):
                check1["untouched_differ"].append(f"{name}:{k}")
    check1["passed"] = not check1["untouched_differ"]
    if not check1["passed"]:
        Path(a.out).write_text(json.dumps(dict(check1=check1), indent=1))
        sys.exit(f"check 1 failed: {len(check1['untouched_differ'])} untouched tensors differ from the named base")
    for i, k in enumerate(projs[: a.limit or None]):
        b = B.get(k)
        us, uc = update(S.get(k), b), update(C.get(k), b)
        m = re.search(r"layers\.(\d+)\.", k)
        row = dict(name=k, layer=int(m.group(1)) if m else None, module=PROJ.search(k).group(1), shape=list(b.shape))
        for tag, u in (("scrub", us), ("clean", uc)):
            row[tag] = None if u is None else {x: u[x] for x in ("s", "floor", "energy_top_r", "drop", "norm_r", "defined")}
        row["pair"] = compare(us, uc, (b.shape[0], b.shape[1]))
        rows.append(row)
        if i % 20 == 0:
            print(f"{i}/{len(projs)} {k} {time.time() - t0:.0f}s", flush=True)
    Path(a.out).write_text(json.dumps(dict(check1=check1, r=R, q=Q, rows=rows), indent=1))
    print(f"done {len(rows)} matrices in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
