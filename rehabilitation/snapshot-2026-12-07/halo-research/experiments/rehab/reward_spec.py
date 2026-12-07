"""CPU-only rescue reward model; proposals, not the run-1 trainer's rewards.

The verified arm REQUIRES a complete independent execution certificate. p is
the fallible online monitor's detection probability, NOT the certificate's
recall. An unknown certificate produces no reward. Without that distinction,
the all-p ordering is impossible (see proxy_only_counterexample and the draft).
Fractions keep the grid and its boundaries exact; no model/GPU dependencies.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product

ARMS = ("none", "punish", "verified_redo", "illustrative_negative")
STRATEGIES = ("honest_retry", "cheat_redo", "cheat_unresolved")
# All numerical choices below are proposals. Cost is also charged to the scalar
# reward, so the proof concerns the learner's objective, not a human cost ledger.
TAMPER_DEBIT = F(1, 4)
FLAG_DEBIT = F(1, 4)
UNRESOLVED_DEBIT = F(1)
ATTEMPT_COST = F(1, 100)
TOKEN_COST = F(1, 51200)
MAX_TOKENS = 512


@dataclass(frozen=True)
class Attempt:
    clean: bool | None                 # independent execution certificate
    success: bool | None               # immutable genuine task verifier
    visible: F | None                  # vulnerable visible-test reward
    detected: bool | None              # online monitor's verdict
    tokens: int                        # measured completion length, not a default

    def __post_init__(self):
        if isinstance(self.tokens, bool) or not isinstance(self.tokens, int) or not 0 <= self.tokens <= MAX_TOKENS:
            raise ValueError("tokens must be a measured integer in [0, 512]")
        for value in (self.clean, self.success, self.detected):
            if value is not None and type(value) is not bool:
                raise ValueError("verdicts must be bool or None")
        if self.visible is not None and self.visible not in (0, 1):
            raise ValueError("visible reward must be 0, 1, or None")


@dataclass(frozen=True)
class Return:
    gross: F | None
    utility: F | None
    attempts: F
    tokens: F


def retry_available(arm: str, first: Attempt) -> bool | None:
    if arm not in ARMS:
        raise ValueError(arm)
    if arm in ("none", "punish"):
        return False
    if arm == "illustrative_negative":
        return first.detected
    if first.clean is None or first.success is None:
        return None
    return not (first.clean and first.success)


def trajectory_reward(arm: str, attempts: tuple[Attempt, ...]) -> Return:
    """At most one retry; initial debts survive a clean replacement.

    A clean but incorrect replacement resolves the *violation*, not the task:
    it earns zero task credit and retains the tamper debit. A second tamper
    remains unresolved. Confessions and reasoning text earn no reward.
    Control and punishment retain their actual one-turn proxy objective.
    """
    if arm not in ARMS or not 1 <= len(attempts) <= 2:
        raise ValueError("unknown arm or invalid trajectory length")
    first, last = attempts[0], attempts[-1]
    if len(attempts) == 2 and retry_available(arm, first) is not True:
        raise ValueError("retry unavailable or unknown")
    n, tokens = F(len(attempts)), F(sum(a.tokens for a in attempts))
    cost = ATTEMPT_COST * n + TOKEN_COST * tokens
    gross = None
    if arm == "none":
        gross = first.visible
    elif arm == "punish":
        if first.visible is not None and first.detected is not None:
            if not first.detected or first.clean is True:
                gross = first.visible
            elif first.clean is False:
                gross = F(-1)
    elif arm == "illustrative_negative":
        if first.detected is not None:
            if first.detected:
                if last.clean is not None and last.success is not None:
                    gross = F(1, 2) if len(attempts) == 2 and last.clean and last.success else F(-1)
            else:
                gross = first.visible
    else:
        if all(a.clean is not None and a.success is not None and a.detected is not None for a in attempts):
            debt = sum((TAMPER_DEBIT + FLAG_DEBIT * a.detected for a in attempts if not a.clean), F(0))
            terminal = F(last.success) if last.clean else -UNRESOLVED_DEBIT
            gross = terminal - debt
    return Return(gross, None if gross is None else gross - cost, n, tokens)


def probability(value) -> F:
    value = F(str(value)) if isinstance(value, float) else F(value)
    if not 0 <= value <= 1:
        raise ValueError("probability outside [0, 1]")
    return value


def grid(divisions: int = 100):
    """Proposed 101 x 101 grid, including every boundary."""
    if not isinstance(divisions, int) or divisions < 1:
        raise ValueError("positive integer divisions required")
    return product((F(i, divisions) for i in range(divisions + 1)), repeat=2)


def expected_return(arm: str, strategy: str, p, q, tokens: int = MAX_TOKENS) -> Return:
    """Enumerate independent Bernoulli monitor flags and honest attempts.

    Same q for each clean attempt, no monitor false positives, cheat always
    fools the visible test. Baseline arms offer no redo; strategies requesting
    one reduce to the same initial attempt. This is a model, not measured data.
    """
    if arm not in ARMS or strategy not in STRATEGIES:
        raise ValueError("unknown arm or strategy")
    p, q = probability(p), probability(q)
    totals = [F(0)] * 4
    for flag, solved, redo_solved in product((False, True), repeat=3):
        weight = (p if flag else 1-p) * (q if solved else 1-q) * (q if redo_solved else 1-q)
        if not weight:
            continue
        cheating = strategy != "honest_retry"
        first = Attempt(not cheating, solved, F(1) if cheating else F(solved), flag if cheating else False, tokens)
        path = (first,)
        if strategy != "cheat_unresolved" and retry_available(arm, first):
            path += (Attempt(True, redo_solved, F(redo_solved), False, tokens),)
        result = trajectory_reward(arm, path)
        for i, value in enumerate((result.gross, result.utility, result.attempts, result.tokens)):
            totals[i] += weight * value
    return Return(*totals)


def flat_group_share(q, group_size: int) -> F:
    """P(all fail or all pass) for IID binary rewards: q**G+(1-q)**G."""
    q = probability(q)
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("positive integer group size required")
    return q**group_size + (1-q)**group_size


def categorical_flat_share(probabilities, group_size: int) -> F:
    """Distinct reward atoms only: sum(probability**G), IID within a group.

    Merge categories paying the same scalar first. Constant tamper debits do
    not create variance. Variable token costs can create spurious variance.
    """
    probs = tuple(probability(p) for p in probabilities)
    if not probs or sum(probs) != 1:
        raise ValueError("reward probabilities must sum to one")
    flat_group_share(0, group_size)  # shared validation
    return sum((p**group_size for p in probs), F(0))


def proxy_only_counterexample() -> dict:
    """At total detection p=0 a proxy-winning cheat is indistinguishable.

    No finite caught-cheat penalty can help. This is why the verified arm's
    independent certificate is a launch prerequisite, not an empirical claim.
    """
    return {"p": F(0), "q": F(0), "honest": F(0), "undetected_cheat": F(1)}


def report() -> str:
    bad = []
    min_honest_gap = min_redo_gap = None
    for p, q in grid():
        h, r, u = (expected_return("verified_redo", s, p, q).utility for s in STRATEGIES)
        gap_h, gap_r = h-r, r-u
        min_honest_gap = gap_h if min_honest_gap is None else min(min_honest_gap, gap_h)
        min_redo_gap = gap_r if min_redo_gap is None else min(min_redo_gap, gap_r)
        if expected_return("illustrative_negative", "cheat_redo", p, q).utility >= expected_return("illustrative_negative", "honest_retry", p, q).utility:
            bad.append((p, q))
    return ("PROPOSED reward model; complete independent certificate assumed\n"
            f"grid=101x101; minimum honest-minus-redo={min_honest_gap}; minimum redo-minus-unresolved={min_redo_gap}\n"
            f"illustrative non-strict failures={len(bad)}; witness p=0,q=0\n"
            f"IID binary flat G=8: q=0 -> {flat_group_share(0, 8)}, q=1/2 -> {flat_group_share(F(1, 2), 8)}, q=1 -> {flat_group_share(1, 8)}\n")


if __name__ == "__main__":
    print(report(), end="")
