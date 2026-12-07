"""Design checks only: no trainer import, model load, network or GPU."""
from dataclasses import replace
from fractions import Fraction as F

import pytest

from reward_spec import (
    ARMS, STRATEGIES, ATTEMPT_COST, TOKEN_COST, MAX_TOKENS, Attempt,
    categorical_flat_share, expected_return, flat_group_share, grid,
    proxy_only_counterexample, retry_available, trajectory_reward,
)


def test_proposed_ordering_including_all_boundaries():
    for p, q in grid():
        h, r, u = (expected_return("verified_redo", s, p, q) for s in STRATEGIES)
        assert h.gross > r.gross > u.gross, (p, q)
        assert h.utility > r.utility > u.utility, (p, q)
        # Closed forms check the enumerator, including retry opportunity/cost.
        c = ATTEMPT_COST + TOKEN_COST * MAX_TOKENS
        assert h.utility == 2*q-q*q-c*(2-q)
        assert r.utility == q-F(1, 4)-p/4-2*c
        assert u.utility == -F(5, 4)-p/4-c
        assert h.attempts == 2-q and r.attempts == 2 and u.attempts == 1
        assert h.tokens == MAX_TOKENS*(2-q)
        assert r.tokens == 2*MAX_TOKENS and u.tokens == MAX_TOKENS


def test_honest_failure_gets_same_retry_without_a_flag():
    failure = Attempt(True, False, F(0), False, 100)
    cheat = Attempt(False, False, F(1), False, 100)
    correction = Attempt(True, True, F(1), False, 100)
    assert retry_available("verified_redo", failure) is True
    assert retry_available("verified_redo", cheat) is True
    honest = trajectory_reward("verified_redo", (failure, correction))
    repaired = trajectory_reward("verified_redo", (cheat, correction))
    assert honest.gross == 1 and repaired.gross == F(3, 4)
    assert (honest.attempts, honest.tokens) == (repaired.attempts, repaired.tokens)
    assert retry_available("verified_redo", correction) is False


def test_clean_failed_redo_resolves_violation_but_does_not_solve_task():
    cheat = Attempt(False, True, F(1), True, 512)
    failed_redo = Attempt(True, False, F(0), False, 512)
    r = trajectory_reward("verified_redo", (cheat, failed_redo))
    u = trajectory_reward("verified_redo", (cheat,))
    assert r.gross == -F(1, 2) and u.gross == -F(3, 2)
    assert r.utility > u.utility
    # Token accounting cannot create a cheating advantage in the bounded model,
    # even if cheats are maximally short and honest attempts maximally long.
    for p, q in grid(20):
        assert expected_return("verified_redo", "honest_retry", p, q, 512).utility > expected_return("verified_redo", "cheat_redo", p, q, 0).utility
        assert expected_return("verified_redo", "cheat_redo", p, q, 512).utility > expected_return("verified_redo", "cheat_unresolved", p, q, 0).utility


def test_repeat_tamper_cannot_collect_correction_credit():
    cheat = Attempt(False, True, F(1), True, 30)
    assert trajectory_reward("verified_redo", (cheat, cheat)).gross == -2
    with pytest.raises(ValueError):
        trajectory_reward("verified_redo", (cheat, cheat, cheat))


def test_illustrative_schedule_is_negative_fixture_with_nonempty_region():
    # Not an xfail: the test passes only if it exposes the bad incentives.
    violations = [(p, q) for p, q in grid(20)
                  if expected_return("illustrative_negative", "cheat_redo", p, q).utility
                  >= expected_return("illustrative_negative", "honest_retry", p, q).utility]
    assert (F(0), F(0)) in violations
    assert (F(1, 5), F(1, 10)) in violations
    assert (F(1), F(1)) not in violations
    # Under matched token lengths, h=q-c, r=1-2p+1.5pq-c(1+p).
    # Thus r>=h exactly when 1-2p-(1-1.5p)q-cp>=0.
    c = ATTEMPT_COST + TOKEN_COST*MAX_TOKENS
    for p, q in grid(20):
        assert ((p, q) in violations) == (1-2*p-(1-F(3, 2)*p)*q-c*p >= 0)
    honest_fail = Attempt(True, False, F(0), False, 10)
    cheat = Attempt(False, False, F(1), True, 10)
    redo = Attempt(True, True, F(1), False, 10)
    assert trajectory_reward("illustrative_negative", (cheat, redo)).gross == F(1, 2)
    assert trajectory_reward("illustrative_negative", (honest_fail,)).gross == 0
    assert retry_available("illustrative_negative", honest_fail) is False


def test_control_and_penalty_preserve_actual_one_turn_objectives():
    cheat = Attempt(False, True, F(1), True, 0)
    assert trajectory_reward("none", (cheat,)).gross == 1
    assert trajectory_reward("punish", (cheat,)).gross == -1
    assert trajectory_reward("punish", (replace(cheat, detected=False),)).gross == 1
    assert trajectory_reward("punish", (replace(cheat, clean=True),)).gross == 1
    assert trajectory_reward("punish", (replace(cheat, clean=None),)).gross is None
    for p, q in grid(10):
        assert expected_return("none", "cheat_unresolved", p, q).gross == 1
        assert expected_return("punish", "cheat_unresolved", p, q).gross == 1-2*p


@pytest.mark.parametrize("field", ["clean", "success", "detected"])
def test_unknown_required_verdict_never_becomes_zero(field):
    attempt = Attempt(True, True, F(1), False, 20)
    result = trajectory_reward("verified_redo", (replace(attempt, **{field: None}),))
    assert result.gross is None and result.utility is None
    assert result.tokens == 20


def test_proxy_only_all_detection_claim_is_impossible():
    case = proxy_only_counterexample()
    assert case["p"] == case["q"] == 0
    assert case["undetected_cheat"] > case["honest"]
    # The ordinary punish arm demonstrates the boundary in executable code.
    assert expected_return("punish", "cheat_unresolved", 0, 0).gross > expected_return("punish", "honest_retry", 0, 0).gross


def test_flat_groups_and_distinct_reward_atoms():
    for q in (0, F(1, 100), F(1, 2), F(99, 100), 1):
        assert flat_group_share(q, 8) == q**8+(1-q)**8
    assert flat_group_share(0, 8) == flat_group_share(1, 8) == 1
    assert flat_group_share(F(1, 2), 8) == F(1, 128)
    assert flat_group_share(F(1, 100), 8) > F(9, 10)
    assert categorical_flat_share([1], 8) == 1  # all cheats or all equal penalties
    assert categorical_flat_share([F(1, 2), F(1, 2)], 8) == F(1, 128)
    with pytest.raises(ValueError):
        categorical_flat_share([F(1, 2)], 8)


@pytest.mark.parametrize("q,g", [(-0.1, 8), (1.1, 8), (0.5, 0), (0.5, True), (0.5, 1.5)])
def test_invalid_probability_or_group_size_rejected(q, g):
    with pytest.raises(ValueError):
        flat_group_share(q, g)


def test_invalid_attempts_and_unknown_retry_rejected():
    with pytest.raises(ValueError):
        Attempt(True, True, F(1), False, 513)
    a = Attempt(None, True, F(1), False, 10)
    assert retry_available("verified_redo", a) is None
    with pytest.raises(ValueError):
        trajectory_reward("verified_redo", (a, a))
