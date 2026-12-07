import torch
import surgery as S


def fake(r=4, alpha=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    p = "m.layers.0.q_proj"
    w = {p + ".lora_A.weight": torch.randn(r, 6, generator=g), p + ".lora_B.weight": torch.randn(5, r, generator=g)}
    cfg = dict(r=r, lora_alpha=alpha, target_modules=["q_proj"], base_model_name_or_path="x")
    return cfg, w, p


def test_shrink_scales_the_change_exactly():
    cfg, w, p = fake()
    assert torch.allclose(S.delta(cfg, S.shrink(cfg, w, 0.5), p), 0.5 * S.delta(cfg, w, p), atol=1e-6)


def test_merge_is_the_weighted_sum_of_the_changes_even_with_different_scalings():
    c1, w1, p = fake(r=4, alpha=8, seed=1)
    c2, w2, _ = fake(r=4, alpha=16, seed=2)
    cfg, w = S.merge(c1, w1, c2, w2, 0.5, 0.5)
    want = 0.5 * S.delta(c1, w1, p) + 0.5 * S.delta(c2, w2, p)
    assert cfg["r"] == 8
    assert torch.allclose(S.delta(cfg, w, p), want, atol=1e-5)


def test_merge_with_itself_at_half_and_half_is_the_identity():
    c, w, p = fake(seed=3)
    cfg, m = S.merge(c, w, c, w, 0.5, 0.5)
    assert torch.allclose(S.delta(cfg, m, p), S.delta(c, w, p), atol=1e-5)


def test_project_removes_exactly_the_top_k_change_directions():
    torch.manual_seed(3)
    cfg = dict(r=4, lora_alpha=8, target_modules=["q"], base_model_name_or_path="x")
    k = "m.q_proj.lora_"
    w0 = {k + "A.weight": torch.randn(4, 12), k + "B.weight": torch.randn(10, 4)}
    w1 = {k + "A.weight": w0[k + "A.weight"].clone(), k + "B.weight": w0[k + "B.weight"] + torch.randn(10, 4)}
    out, stats = S.project(cfg, w1, cfg, w0, 2)
    D = S.delta(cfg, w1, "m.q_proj") - S.delta(cfg, w0, "m.q_proj")
    U = torch.linalg.svd(D.double(), full_matrices=False)[0][:, :2]
    new = S.delta(cfg, out, "m.q_proj").double()
    assert torch.allclose(U.T @ new, torch.zeros(2, 12, dtype=torch.double), atol=1e-5)
    old = S.delta(cfg, w1, "m.q_proj").double()
    P = torch.eye(10, dtype=torch.double) - U @ U.T
    assert torch.allclose(new, P @ old, atol=1e-5)
    assert torch.equal(out[k + "A.weight"], w1[k + "A.weight"])
