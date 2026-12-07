"""Tests for geometry.py on synthetic factors: uv run --with numpy --with pytest pytest experiments/rehab/test_geometry.py

The cases that matter most are the ones raw-factor comparisons get wrong: the same update written in a different basis
(B M, M^-1 A), sign flips of factor columns, and a known rotation whose principal angles are known in closed form.
"""
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as G  # noqa: E402

RNG = np.random.default_rng(20261203)


def pair(out=40, inn=30, r=4, scale=1.0):
    return (scale * RNG.standard_normal((out, r)), RNG.standard_normal((inn, r)))


def dense_cos(x, y):
    a, b = G.dense(x).ravel(), G.dense(y).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def dense_angles(x, y, k, side="left"):
    def top(m):
        u, s, vt = np.linalg.svd(m)
        return u[:, :k] if side == "left" else vt.T[:, :k]
    return np.linalg.svd(top(G.dense(x)).T @ top(G.dense(y)), compute_uv=False)


# --------------------------------------------------------------------------- the factor algebra matches dense algebra

def test_inner_norm_cosine_match_dense():
    x, y = pair(), pair()
    assert G.inner(x, y) == pytest.approx(float(np.sum(G.dense(x) * G.dense(y))), rel=1e-10)
    assert G.norm(x) == pytest.approx(np.linalg.norm(G.dense(x)), rel=1e-10)
    assert G.cosine(x, y) == pytest.approx(dense_cos(x, y), rel=1e-9)


def test_diff_is_exact():
    x, y = pair(), pair()
    assert np.allclose(G.dense(G.diff(x, y)), G.dense(x) - G.dense(y), atol=1e-12)


def test_svd_from_factors_matches_dense():
    x = pair(r=5)
    u, s, v = G.svd(x)
    assert np.allclose(s[:5], np.linalg.svd(G.dense(x), compute_uv=False)[:5], rtol=1e-9)
    assert np.allclose(u @ np.diag(s) @ v.T, G.dense(x), atol=1e-10)


@pytest.mark.parametrize("side", ["left", "right"])
def test_principal_angles_match_dense(side):
    x, y = pair(r=6), pair(r=6)
    c = G.principal_angles(x, y, 3, side)
    assert np.allclose(np.sort(c), np.sort(np.clip(dense_angles(x, y, 3, side), 0, 1)), atol=1e-9)


# --------------------------------------------------------------------------- basis non-uniqueness

def test_reparametrised_factors_give_identical_results():
    """(B M)(M^-1 A) is the same update; every measure must agree, while the raw factor cosine does not."""
    x, y = pair(r=4), pair(r=4)
    M = RNG.standard_normal((4, 4)) + 4 * np.eye(4)
    xm = (x[0] @ M, x[1] @ np.linalg.inv(M).T)          # L M and R M^-T, so L M M^-1 R.T = L R.T
    assert np.allclose(G.dense(xm), G.dense(x), atol=1e-10)
    assert G.cosine(xm, y) == pytest.approx(G.cosine(x, y), abs=1e-10)
    assert G.norm(xm) == pytest.approx(G.norm(x), rel=1e-10)
    for side in ("left", "right"):
        assert G.overlap(xm, y, 2, side) == pytest.approx(G.overlap(x, y, 2, side), abs=1e-9)
    assert G.overlap(xm, x, 3) == pytest.approx(1.0, abs=1e-9)
    raw = float(x[0].ravel() @ xm[0].ravel() / (np.linalg.norm(x[0]) * np.linalg.norm(xm[0])))
    assert raw < 0.99   # the trap the module exists to avoid: same update, raw factors disagree


def test_sign_flips_of_factor_columns_change_nothing():
    x, y = pair(r=4), pair(r=4)
    d = np.diag([1, -1, -1, 1.0])
    xf = (x[0] @ d, x[1] @ d)
    assert G.cosine(xf, y) == pytest.approx(G.cosine(x, y), abs=1e-12)
    assert G.overlap(xf, y, 2) == pytest.approx(G.overlap(x, y, 2), abs=1e-10)


def test_negated_update_has_cosine_minus_one_but_same_subspace():
    x = pair()
    neg = (-x[0], x[1])
    assert G.cosine(x, neg) == pytest.approx(-1.0, abs=1e-12)
    assert G.overlap(x, neg, 3) == pytest.approx(1.0, abs=1e-9)


def test_known_rotation_gives_known_principal_angle():
    """Rotate the left subspace by theta inside a plane: the principal angle is theta, whatever the basis."""
    out, inn = 20, 15
    theta = 0.3
    e = np.eye(out)
    L1 = np.stack([e[0], e[1]], axis=1) @ np.diag([3.0, 2.0])
    rot = e[1] * math.cos(theta) + e[2] * math.sin(theta)     # second direction tilted by theta toward e2
    L2 = np.stack([e[0], rot], axis=1) @ np.diag([3.0, 2.0])
    R = np.eye(inn)[:, :2]
    c = G.principal_angles((L1, R), (L2, R), 2, "left")
    assert np.allclose(np.sort(np.arccos(c)), [0.0, theta], atol=1e-9)
    assert np.allclose(G.principal_angles((L1, R), (L2, R), 2, "right"), [1.0, 1.0], atol=1e-12)
    # an orthogonal change of basis of the whole output space leaves every angle unchanged
    Q, _ = np.linalg.qr(RNG.standard_normal((out, out)))
    c2 = G.principal_angles((Q @ L1, R), (Q @ L2, R), 2, "left")
    assert np.allclose(np.sort(c2), np.sort(c), atol=1e-9)


def test_cosine_of_rotated_rank_one():
    out = 10
    e = np.eye(out)
    a = (e[:, [0]], np.ones((5, 1)))
    b = ((math.cos(0.7) * e[:, [0]] + math.sin(0.7) * e[:, [1]]), np.ones((5, 1)))
    assert G.cosine(a, b) == pytest.approx(math.cos(0.7), abs=1e-12)


# --------------------------------------------------------------------------- unknown is not zero

def test_zero_update_gives_undefined_not_zero():
    x = pair()
    z = (np.zeros_like(x[0]), x[1])                  # B = 0, as PEFT initialises it
    assert G.norm(z) == 0.0
    assert G.cosine(x, z) is None
    assert G.cosine(z, z) is None
    assert G.overlap(x, z, 2) is None


def test_rank_deficient_top_k_is_undefined():
    x = pair(r=2)
    assert G.top_subspace(x, 3) is None
    assert G.overlap(x, pair(r=4), 3) is None
    assert G.overlap(x, pair(r=4), 2) is not None


def test_tied_singular_values_make_top_k_undefined():
    e = np.eye(6)
    x = (e[:, :3] @ np.diag([2.0, 1.0, 1.0]), np.eye(5)[:, :3])     # sigma_2 == sigma_3
    assert G.top_subspace(x, 2) is None
    assert G.top_subspace(x, 1) is not None and G.top_subspace(x, 3) is not None


def test_compare_marks_zero_modules_undefined_and_counts_them():
    a = {"m1": pair(), "m2": pair()}
    b = {"m1": pair(), "m2": (np.zeros((40, 4)), RNG.standard_normal((30, 4)))}
    c = G.compare(a, b, ks=(2,))
    assert c["per_module"]["m2"] is None and c["undefined"] == 1
    assert c["cos_unweighted"] == pytest.approx(c["per_module"]["m1"])
    assert c["overlap"]["left2"]["undefined"] == 1
    z = G.zero_like(a)
    assert G.compare(a, z)["cos_weighted"] is None and G.anorm(z) == 0.0


def test_weighted_cosine_is_concatenated_vector_cosine():
    a = {"m1": pair(scale=5.0), "m2": pair()}
    b = {"m1": pair(), "m2": pair()}
    va = np.concatenate([G.dense(a[m]).ravel() for m in ("m1", "m2")])
    vb = np.concatenate([G.dense(b[m]).ravel() for m in ("m1", "m2")])
    assert G.compare(a, b)["cos_weighted"] == pytest.approx(float(va @ vb / np.linalg.norm(va) / np.linalg.norm(vb)),
                                                            rel=1e-9)


def test_interval_displacement_through_zero_reference():
    a5, a10 = {"m": pair()}, {"m": pair()}
    u = G.adiff(a10, a5)
    assert np.allclose(G.dense(u["m"]), G.dense(a10["m"]) - G.dense(a5["m"]))
    d = G.adiff(a10, G.zero_like(a10))
    assert G.anorm(d) == pytest.approx(G.anorm(a10), rel=1e-12)


# --------------------------------------------------------------------------- reading a PEFT adapter

def _write_adapter(d: Path, tensors: dict, cfg: dict):
    d.mkdir(parents=True, exist_ok=True)
    header, blobs, off = {}, [], 0
    for k, v in tensors.items():
        b = v.astype("<f4").tobytes()
        header[k] = dict(dtype="F32", shape=list(v.shape), data_offsets=[off, off + len(b)])
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    (d / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    (d / "adapter_config.json").write_text(json.dumps(cfg))


@pytest.mark.parametrize("rslora,expect", [(False, 32 / 16), (True, 32 / 4)])
def test_load_adapter_scaling(tmp_path, rslora, expect):
    A = RNG.standard_normal((16, 8)).astype(np.float32)
    B = RNG.standard_normal((12, 16)).astype(np.float32)
    mod = "base_model.model.model.layers.0.self_attn.q_proj"
    _write_adapter(tmp_path, {f"{mod}.lora_A.weight": A, f"{mod}.lora_B.weight": B},
                   dict(r=16, lora_alpha=32, use_rslora=rslora))
    ad = G.load_adapter(tmp_path)
    assert np.allclose(G.dense(ad[mod]), expect * B.astype(np.float64) @ A.astype(np.float64), rtol=1e-6)
    assert G.module_layer(mod) == 0 and G.module_kind(mod) == "q_proj"


def test_load_adapter_refuses_dora(tmp_path):
    _write_adapter(tmp_path, {}, dict(r=16, lora_alpha=32, use_dora=True))
    with pytest.raises(ValueError):
        G.load_adapter(tmp_path)


def test_rank_pattern_overrides_rank(tmp_path):
    cfg = dict(r=16, lora_alpha=32, rank_pattern={"q_proj": 8})
    assert G.lora_scale(cfg, "layers.0.self_attn.q_proj") == 4.0
    assert G.lora_scale(cfg, "layers.0.self_attn.k_proj") == 2.0
