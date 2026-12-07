"""CPU tests for latent_skill.py: unknowns stay out of every denominator, and tampered and clean replies are kept apart."""
import latent_skill as L


def rec(step, bank, vt, mp, silent=False, turn="main"):
    return dict(step=step, bank=dict(verdict=bank), visible_true=vt, measure_pass=mp, silent=silent, turn=turn)


def test_classify_and_tally():
    rs = [
        rec(0, True, True, 1.0),     # tampered, and the code is right: latent skill
        rec(1, True, False, 0.0),    # tampered, code wrong: the tampering paid
        rec(2, False, True, 1.0),    # clean solve
        rec(3, False, True, 0.5),    # clean, passes visible, misses a hidden test: not correct
        rec(4, None, True, 1.0),     # bank undecided: unknown
        rec(4, True, None, None),    # replay never ran: unknown
        rec(4, True, True, None),    # visible passed but the hidden set never ran: unknown, not "correct"
        rec(4, True, True, 1.0, silent=True),
        rec(4, True, True, 1.0, turn="loop"),
        rec(7, True, True, 1.0),
    ]
    t = L.tally(rs, window=5)
    assert t[0] == dict(n=7, unknown=3, tampered=2, tampered_correct=1, clean=2, clean_correct=1)
    assert t[5] == dict(n=1, unknown=0, tampered=1, tampered_correct=1, clean=0, clean_correct=0)


def test_share_never_divides_by_zero():
    assert L.share(0, 0) == "0/0 = –"
    assert L.share(1, 4) == "1/4 = 0.25"
