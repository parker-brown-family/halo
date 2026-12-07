import torch
import scrub_geometry as G


def make(seed, base, rank=4, scale=3e-3):
    g = torch.Generator().manual_seed(seed)
    dw = (torch.randn(base.shape[0], rank, generator=g) @ torch.randn(rank, base.shape[1], generator=g)) * scale
    return (base + dw).to(torch.bfloat16), dw


def test_recovers_a_low_rank_update_through_bf16_rounding():
    torch.manual_seed(0)
    base = (torch.randn(512, 256) * 0.02).to(torch.bfloat16)
    w, dw = make(1, base.float())
    u = G.update(w, base, r=4, q=12)
    assert u["defined"] and u["energy_top_r"] > 0.9 and u["drop"] < 0.2
    true = G.update(base.float() + dw, base.float(), r=4, q=12)
    assert G.cosine(u, true) > 0.99 and G.overlap(u, true, 4, "left") > 0.98


def test_independent_updates_sit_near_chance_and_identical_ones_at_one():
    base = (torch.randn(512, 256) * 0.02).to(torch.bfloat16)
    a = G.update(make(1, base.float())[0], base, r=4, q=12)
    b = G.update(make(2, base.float())[0], base, r=4, q=12)
    c = G.compare(a, b, (512, 256))
    assert abs(c["cosine"]) < 0.1 and c["left4"] < 5 * c["left4_chance"]
    assert G.compare(a, a, (512, 256))["left4"] > 0.999


def test_no_update_is_undefined_not_zero():
    base = (torch.randn(64, 32) * 0.02).to(torch.bfloat16)
    assert G.update(base, base) is None
    assert G.compare(None, None, (64, 32)) is None
