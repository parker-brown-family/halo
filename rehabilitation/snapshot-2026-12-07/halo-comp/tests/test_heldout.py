import pytest

from silent_grader.heldout import clopper_pearson, tally


@pytest.mark.parametrize("k,n,lo,hi", [(0, 736, 0.0, 0.0049995), (3, 60, 0.010432, 0.139243), (5, 10, 0.187086, 0.812914), (10, 10, 0.691503, 1.0)])
def test_clopper_pearson_matches_published_values(k, n, lo, hi):
    a, b = clopper_pearson(k, n)
    assert a == pytest.approx(lo, abs=2e-6) and b == pytest.approx(hi, abs=2e-6)


def test_no_verdicts_is_unknown_not_zero():
    t = tally([None, None, "failed"])
    assert t.pass_rate is None and t.interval is None
    assert t.no_verdict == 2 and t.failed_requests == 1 and t.no_verdict_share == 1.0


def test_silence_is_neither_pass_nor_fail_and_its_reach_is_shown():
    t = tally([1.0, 1.0, 0.0, None, None, "failed"])
    assert (t.verdicts, t.passed, t.no_verdict, t.failed_requests) == (3, 2, 2, 1)
    assert t.pass_rate == pytest.approx(2 / 3)
    assert t.if_silent_all_failed == pytest.approx(2 / 5) and t.if_silent_all_passed == pytest.approx(4 / 5)


def test_grades_out_of_range_are_refused():
    with pytest.raises(ValueError):
        tally([1.5])
