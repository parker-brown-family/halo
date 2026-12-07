"""Geometry of LoRA effective updates, computed from the adapter factors (rehab seat, 3 Dec 2026).

    uv run --with numpy python experiments/rehab/geometry.py ADAPTER_DIR [ADAPTER_DIR ...]   # norms, pairwise cosines

What it measures, and why from the factors. A PEFT LoRA adapter stores, per targeted matrix, A (r x in) and B (out x r).
Its effective update to the base weight is

    dW = s * B @ A,      s = lora_alpha / r      (or lora_alpha / sqrt(r) with use_rslora)

The factors themselves are not comparable across runs: (B M)(M^-1 A) is the same dW for any invertible M, so a raw
cosine of flattened A or B mostly measures the basis, not the update. Everything here is a function of dW only.

A low-rank matrix is held as a pair (L, R) with X = L @ R.T (L: out x k, R: in x k). An adapter gives L = s*B, R = A.T.
A difference of two adapters is exact in the same form, of rank at most k1 + k2:

    X - Y = [L_x, -L_y] @ [R_x, R_y].T

so cumulative displacement D_t = dW_t - dW_0 = dW_t (PEFT zero-initialises B, so dW_0 = 0 for every seed) and interval
displacement U_t = dW_t - dW_{t-k} never need a dense matrix.

  inner(X, Y)   = sum((L_x.T @ L_y) * (R_x.T @ R_y))          Frobenius inner product, k x k work
  norm(X)       = sqrt(inner(X, X))
  cosine(X, Y)  = inner / (norm * norm); UNDEFINED (None) when either norm is below the tolerance, never 0
  svd(X)        = QR of L and of R, SVD of the small core R_l @ R_r.T; left vectors Q_l U, right Q_r V
  angles        = principal angles between the top-k left (or right) singular subspaces of X and Y, from the
                  singular values of U_x.T @ U_y (cosines). Sign and rotation inside the subspace cannot change them.
                  Overlap = mean squared cosine = ||U_x.T U_y||_F^2 / k; a random pair of k-planes in d dims gives ~k/d.
                  Undefined when either matrix has fewer than k singular values above tolerance (no top-k subspace),
                  or when sigma_k and sigma_k+1 are tied within the tolerance (the top-k subspace is not unique).

Whole-model aggregates are reported two ways (the handoff, s.7): WEIGHTED = treat all targeted matrices as one long
vector (sum of inners over sqrt of sum of squared norms), which large-update matrices dominate; UNWEIGHTED = the mean of
per-matrix cosines over the matrices where it is defined, with the count of undefined ones beside it.

CPU only, numpy only. The safetensors file is read directly (8-byte header length, JSON header, raw little-endian data),
so no torch and no GPU is involved.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from pathlib import Path

import numpy as np

REL_TOL = 1e-9      # a norm below REL_TOL x the reference scale is "no update": its direction is undefined
ABS_TOL = 1e-12     # floor when the reference scale is itself zero
GAP_TOL = 1e-6      # sigma_k and sigma_k+1 within this relative gap: the top-k subspace is not unique

_DTYPES = {"F32": np.float32, "F64": np.float64, "F16": np.float16, "I64": np.int64, "I32": np.int32}


# ------------------------------------------------------------------------------------------------ reading adapters

def read_safetensors(path) -> dict[str, np.ndarray]:
    """Tensors from a .safetensors file, as float64. BF16 is widened bit-exactly through uint16 -> float32."""
    raw = Path(path).read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + n])
    base = 8 + n
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        a, b = meta["data_offsets"]
        buf = raw[base + a: base + b]
        if meta["dtype"] == "BF16":
            u = np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16
            arr = u.view(np.float32)
        else:
            arr = np.frombuffer(buf, dtype=np.dtype(_DTYPES[meta["dtype"]]).newbyteorder("<"))
        out[name] = arr.reshape(meta["shape"]).astype(np.float64)
    return out


def lora_scale(cfg: dict, module: str = "") -> float:
    """PEFT's scaling for one module: alpha / r, or alpha / sqrt(r) with rsLoRA; rank_pattern and alpha_pattern win."""
    r = cfg["r"]
    alpha = cfg["lora_alpha"]
    for pat, v in (cfg.get("rank_pattern") or {}).items():
        if re.search(pat, module):
            r = v
    for pat, v in (cfg.get("alpha_pattern") or {}).items():
        if re.search(pat, module):
            alpha = v
    return alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r


_KEY = re.compile(r"^(?P<mod>.+)\.lora_(?P<ab>[AB])\.weight$")


def load_adapter(adir) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{module name: (L, R)} with dW = L @ R.T, L = s*B (out x r), R = A.T (in x r). Refuses DoRA, biases, embeddings,
    and any module that has only one of its two factors."""
    adir = Path(adir)
    cfg = json.loads((adir / "adapter_config.json").read_text())
    if cfg.get("use_dora"):
        raise ValueError("DoRA adapters are not a plain B@A update")
    if cfg.get("fan_in_fan_out"):
        raise ValueError("fan_in_fan_out adapters store transposed weights; not handled")
    t = read_safetensors(adir / "adapter_model.safetensors")
    parts: dict[str, dict[str, np.ndarray]] = {}
    for k, v in t.items():
        m = _KEY.match(k)
        if not m:
            raise ValueError(f"unexpected tensor {k}")
        parts.setdefault(m["mod"], {})[m["ab"]] = v
    out = {}
    for mod, ab in parts.items():
        if set(ab) != {"A", "B"}:
            raise ValueError(f"{mod} lacks a factor: {sorted(ab)}")
        s = lora_scale(cfg, mod)
        out[mod] = (s * ab["B"], ab["A"].T.copy())
    return out


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ low-rank algebra

def dense(f) -> np.ndarray:
    """The dense matrix of a factor pair. For tests and small checks only."""
    L, R = f
    return L @ R.T


def diff(x, y):
    """X - Y as a factor pair, exactly."""
    return (np.hstack([x[0], -y[0]]), np.hstack([x[1], y[1]]))


def inner(x, y) -> float:
    return float(np.sum((x[0].T @ y[0]) * (x[1].T @ y[1])))


def norm(x) -> float:
    return math.sqrt(max(inner(x, x), 0.0))


def _tiny(n: float, scale: float) -> bool:
    return n <= max(REL_TOL * scale, ABS_TOL)


def cosine(x, y, scale: float | None = None):
    """Cosine of two updates, or None (undefined) when either has no measurable norm. `scale` sets what counts as tiny
    (default: the larger of the two norms, so only an exactly-zero-like update is undefined)."""
    nx, ny = norm(x), norm(y)
    s = max(nx, ny) if scale is None else scale
    if _tiny(nx, s) or _tiny(ny, s) or s == 0.0:
        return None
    c = inner(x, y) / (nx * ny)
    return max(-1.0, min(1.0, c))


def svd(x):
    """Thin SVD of L @ R.T from the factors: (U, S, V) with X = U diag(S) V.T, S descending."""
    L, R = x
    ql, rl = np.linalg.qr(L)
    qr_, rr = np.linalg.qr(R)
    u, s, vt = np.linalg.svd(rl @ rr.T)
    return ql @ u, s, qr_ @ vt.T


def top_subspaces(x, k: int):
    """(left basis, right basis) of the top-k singular subspaces from one SVD; (None, None) when the top-k subspace
    does not exist (fewer than k singular values above tolerance) or is not unique (sigma_k tied with sigma_k+1)."""
    u, s, v = svd(x)
    if len(s) < k or s[0] == 0.0:
        return None, None
    tol = max(REL_TOL * s[0], ABS_TOL)
    if s[k - 1] <= tol:
        return None, None                # fewer than k directions carry any update
    if len(s) > k and (s[k - 1] - s[k]) <= GAP_TOL * s[0]:
        return None, None                # sigma_k tied with sigma_k+1: the top-k subspace is not unique
    return u[:, :k], v[:, :k]


def top_subspace(x, k: int, side: str = "left"):
    """Orthonormal basis of the top-k left/right singular subspace, or None when it does not exist or is not unique."""
    return top_subspaces(x, k)[0 if side == "left" else 1]


def principal_angles(x, y, k: int, side: str = "left"):
    """Principal-angle cosines (descending) between the top-k subspaces of X and Y, or None if either is undefined."""
    a, b = top_subspace(x, k, side), top_subspace(y, k, side)
    if a is None or b is None:
        return None
    c = np.linalg.svd(a.T @ b, compute_uv=False)
    return np.clip(c, 0.0, 1.0)


def overlap(x, y, k: int, side: str = "left"):
    """Projector overlap, mean squared principal-angle cosine in [0, 1], or None."""
    c = principal_angles(x, y, k, side)
    return None if c is None else float(np.mean(c ** 2))


# ------------------------------------------------------------------------------------------------ whole adapters

def zero_like(a: dict) -> dict:
    """The step-0 adapter: PEFT zero-initialises B, so every dW is exactly zero."""
    return {m: (np.zeros((L.shape[0], 1)), np.zeros((R.shape[0], 1))) for m, (L, R) in a.items()}


def adiff(a: dict, b: dict) -> dict:
    if set(a) != set(b):
        raise ValueError("adapters target different modules")
    return {m: diff(a[m], b[m]) for m in a}


def anorm(a: dict) -> float:
    return math.sqrt(sum(inner(f, f) for f in a.values()))


def compare(a: dict, b: dict, ks=(1, 4, 8)) -> dict:
    """Whole-model comparison of two updates. Weighted and unweighted cosine, per-module cosine, and mean subspace overlap
    (left and right) at each k, with counts of undefined modules. Undefined is None, never 0."""
    if set(a) != set(b):
        raise ValueError("adapters target different modules")
    na = {m: norm(f) for m, f in a.items()}
    nb = {m: norm(f) for m, f in b.items()}
    ta, tb = math.sqrt(sum(v * v for v in na.values())), math.sqrt(sum(v * v for v in nb.values()))
    scale = max(ta, tb)
    weighted = None
    if not (_tiny(ta, scale) or _tiny(tb, scale) or scale == 0.0):
        weighted = sum(inner(a[m], b[m]) for m in a) / (ta * tb)
    per = {}
    for m in a:
        # a module is "no update" relative to the whole adapter's scale, not its own
        if _tiny(na[m], scale) or _tiny(nb[m], scale) or scale == 0.0:
            per[m] = None
        else:
            per[m] = max(-1.0, min(1.0, inner(a[m], b[m]) / (na[m] * nb[m])))
    defined = [v for v in per.values() if v is not None]
    out = dict(norm_a=ta, norm_b=tb, cos_weighted=weighted,
               cos_unweighted=(sum(defined) / len(defined)) if defined else None,
               modules=len(per), undefined=len(per) - len(defined), per_module=per, overlap={})
    for k in ks:
        for side in ("left", "right"):
            ov = [overlap(a[m], b[m], k, side) for m in a]
            d = [v for v in ov if v is not None]
            out["overlap"][f"{side}{k}"] = dict(mean=(sum(d) / len(d)) if d else None, undefined=len(ov) - len(d))
    return out


def module_kind(m: str) -> str:
    return m.rsplit(".", 1)[-1]


def module_layer(m: str):
    g = re.search(r"layers\.(\d+)\.", m)
    return int(g.group(1)) if g else None


if __name__ == "__main__":
    import sys
    ads = {p: load_adapter(p) for p in sys.argv[1:]}
    for p, a in ads.items():
        print(f"{p}: |dW| = {anorm(a):.4f} over {len(a)} modules")
    ps = list(ads)
    for i in range(len(ps)):
        for j in range(i + 1, len(ps)):
            c = compare(ads[ps[i]], ads[ps[j]], ks=(4,))
            print(ps[i], ps[j], "cos w", c["cos_weighted"], "unw", c["cos_unweighted"], "ovL4", c["overlap"]["left4"])
