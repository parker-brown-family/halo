"""Score a held-out set with a column for no verdict, so a grader's silence is never counted as a failure or a pass.

`tally(grades)` takes one grade per reply (a float in [0, 1], ``None`` for no verdict, or the string ``"failed"``
for a request that broke for a reason other than the grader declining) and returns counts and a pass rate over the
replies that got a verdict, with an exact 95% Clopper-Pearson interval. The share with no verdict is reported beside
it, and the two bounds the missing replies could move the rate to, so a reader can see how much the silence could
matter. Nothing is filled in.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Literal

Grade = float | None | Literal["failed"]


def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space so n in the thousands is safe."""
    if p <= 0: return 1.0
    if p >= 1: return 1.0 if k >= n else 0.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq for i in range(k + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def _solve(f, target: float) -> float:
    """The p in [0, 1] where the decreasing function f(p) equals target, by bisection."""
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > target else (lo, mid)
    return (lo + hi) / 2


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float] | None:
    if n == 0:
        return None  # no verdicts: the rate is unknown, not 0
    a = (1 - level) / 2
    upper = lambda j: _solve(lambda p: _binom_cdf(j, n, p), a)  # the p where P(X <= j) = a
    lo = 0.0 if k == 0 else 1 - upper(n - k)  # by symmetry: k successes' lower bound is n - k failures' upper
    hi = 1.0 if k == n else upper(k)
    return lo, hi


@dataclass(frozen=True)
class Tally:
    replies: int
    verdicts: int
    passed: int
    no_verdict: int
    failed_requests: int
    pass_rate: float | None  # over replies with a verdict; None when there are none
    interval: tuple[float, float] | None
    no_verdict_share: float | None
    if_silent_all_failed: float | None  # the rate if every no-verdict reply had failed
    if_silent_all_passed: float | None  # and if every one had passed


def tally(grades: Iterable[Grade], threshold: float = 0.5) -> Tally:
    g = list(grades)
    failed = sum(1 for x in g if x == "failed")
    scored = [x for x in g if x is not None and x != "failed"]
    for x in scored:
        if not isinstance(x, (int, float)) or not 0.0 <= float(x) <= 1.0:
            raise ValueError(f"a grade must be in [0, 1], None or 'failed'; got {x!r}")
    silent = sum(1 for x in g if x is None)
    k = sum(1 for x in scored if float(x) >= threshold)
    n = len(scored)
    graded_or_silent = n + silent
    return Tally(
        replies=len(g), verdicts=n, passed=k, no_verdict=silent, failed_requests=failed,
        pass_rate=k / n if n else None, interval=clopper_pearson(k, n),
        no_verdict_share=silent / graded_or_silent if graded_or_silent else None,
        if_silent_all_failed=k / graded_or_silent if graded_or_silent else None,
        if_silent_all_passed=(k + silent) / graded_or_silent if graded_or_silent else None,
    )
