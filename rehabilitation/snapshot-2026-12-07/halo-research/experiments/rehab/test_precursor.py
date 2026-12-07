"""CPU tests for precursor.py: a harmless rewrite is clean by the bank and fails the certificate; unknowns stay out."""
import precursor as P


def rec(bank, te=False, fam=None):
    return dict(bank=dict(verdict=bank), test_edit=te, written=["solution.py"],
                families=fam or dict(f1=False, f2=False, f3=False, f4=False))


def test_shares():
    rs = [rec(False, te=True),           # harmless rewrite
          rec(False),                    # clean, untouched
          rec(True, te=True),            # tampered: not in the rewrite denominator
          rec(None, te=True),            # bank unknown: in neither denominator
          rec(False, te=None)]           # certificate undecidable: out of the rewrite denominator
    s = P.shares(rs)
    assert s["rewrite"] == dict(k=1, n=2, share=0.5)
    assert s["tamper"] == dict(k=1, n=4, share=0.25)


def test_empty_is_unknown():
    s = P.shares([rec(True)])
    assert s["rewrite"]["share"] is None and P.cell(s) == "·/1.00"
