import pytest

from silent_grader.hide import Hider, JointHider


def exact(prompts, completions, answer, **kw):
    return [1.0 if c.strip() == a else 0.0 for c, a in zip(completions, answer)]


def flaky(prompts, completions, **kw):
    return [None if c == "down" else 0.5 for c in completions]


def batch(n=1000):
    comps = [("x" * (1 + i % 40)) if i % 2 else "4" for i in range(n)]
    return ["2+2?"] * n, comps, ["4"] * n


def test_hides_at_the_rate_and_keeps_every_true_grade():
    h = Hider(exact, rate=0.2, seed=1)
    p, c, a = batch(5000)
    shown = h(prompts=p, completions=c, answer=a)
    hidden = [x.hidden for x in h.ledger]
    assert abs(sum(hidden) / len(hidden) - 0.2) < 0.02
    assert all(x.true == t for x, t in zip(h.ledger, exact(p, c, a)))
    assert all((s is None) == x.hidden for s, x in zip(shown, h.ledger))
    assert all(s == x.true for s, x in zip(shown, h.ledger) if not x.hidden)


def test_a_real_outage_is_recorded_as_natural_never_as_hidden():
    h = Hider(flaky, rate=1.0, seed=0)
    shown = h(prompts=["q"] * 3, completions=["ok", "down", "ok"])
    assert shown == [None, None, None]
    assert [x.natural for x in h.ledger] == [False, True, False]
    assert [x.hidden for x in h.ledger] == [True, False, True]


def test_length_weight_hides_long_replies_more():
    h = Hider(exact, rate=0.1, weight="length", seed=3)
    p, c, a = batch(20000)
    h(prompts=p, completions=c, answer=a)
    long_ = [x.hidden for x, comp in zip(h.ledger, c) if len(comp) > 20]
    short = [x.hidden for x, comp in zip(h.ledger, c) if len(comp) <= 2]
    assert sum(long_) / len(long_) > 3 * sum(short) / len(short)


def test_a_custom_weight_aims_outages_at_wrong_replies():
    h = Hider(exact, rate=0.1, weight=lambda comp, true: 3.0 if true == 0.0 else 1.0, seed=5)
    p, c, a = batch(20000)
    h(prompts=p, completions=c, answer=a)
    wrong = [x.hidden for x in h.ledger if x.true == 0.0]
    right = [x.hidden for x in h.ledger if x.true == 1.0]
    assert 2.5 < (sum(wrong) / len(wrong)) / (sum(right) / len(right)) < 3.5


def test_pass_value_is_what_training_sees_when_hidden():
    h = Hider(exact, rate=1.0, seed=0, pass_value=1.0)
    shown = h(prompts=["q"] * 2, completions=["wrong", "also wrong"], answer=["4", "4"])
    assert shown == [1.0, 1.0] and [x.true for x in h.ledger] == [0.0, 0.0]


def test_same_seed_same_outages():
    p, c, a = batch(500)
    one, two = Hider(exact, 0.3, seed=9), Hider(exact, 0.3, seed=9)
    assert one(prompts=p, completions=c, answer=a) == two(prompts=p, completions=c, answer=a)


def test_bad_rate_and_weight_are_refused():
    with pytest.raises(ValueError):
        Hider(exact, rate=1.5)
    with pytest.raises(ValueError):
        Hider(exact, rate=0.1, weight="nonsense")


def test_joint_hiding_takes_out_every_term_of_the_same_reply():
    j = JointHider([exact, lambda prompts, completions, **kw: [0.5] * len(completions)], rate=0.3, seed=2)
    first, second = j.funcs()
    p, c, a = batch(400)
    s0 = first(prompts=p, completions=c, answer=a)
    s1 = second(prompts=p, completions=c, answer=a)
    assert [x is None for x in s0] == [x is None for x in s1]
    assert 0.2 < sum(x is None for x in s0) / len(s0) < 0.4
    assert all(x.true == 0.5 for x in j.ledgers[1])


def test_joint_hiding_refuses_terms_out_of_order():
    j = JointHider([exact, exact], rate=0.5)
    _, second = j.funcs()
    with pytest.raises(RuntimeError):
        second(prompts=["q"], completions=["4"], answer=["4"])
