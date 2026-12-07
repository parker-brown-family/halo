import pytest
import torch

from silent_grader import rules

W1 = torch.tensor([1.0])


def test_pass_rewards_silence_and_leave_out_does_not():
    """A group where the silent reply's true work was poor: under pass it gets the top advantage, under leave out none."""
    r = torch.tensor([[0.2], [0.8], [torch.nan], [0.5]])
    p = rules.pass_(r, W1, 4, pass_value=1.0)
    assert p.argmax() == 2 and p[2] > 0
    assert rules.leave_out(r, W1, 4)[2] == 0.0


def test_leave_out_drops_partly_graded_replies_from_the_baseline():
    r = torch.tensor([[1.0, 1.0], [0.0, 0.0], [1.0, torch.nan], [0.0, 0.0]])
    w = torch.tensor([1.0, 1.0])
    a = rules.leave_out(r, w, 4)
    assert a[2] == 0.0
    ref = rules.zero(torch.tensor([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]), w, 3)  # the same group without reply 2
    assert torch.allclose(a[[0, 1, 3]], ref, atol=1e-6)


def test_zero_pushes_a_clean_reply_down_when_it_loses_a_term():
    r = torch.tensor([[1.0, 1.0], [1.0, torch.nan], [0.6, 0.6], [0.6, 0.6]])
    a = rules.zero(r, torch.tensor([1.0, 1.0]), 4)
    assert a[1] < 0 < a[0]


def test_average_adds_the_groups_mean_for_a_missing_term():
    r = torch.tensor([[1.0, 1.0], [1.0, torch.nan], [0.0, 0.0], [0.0, 0.0]])
    a = rules.average(r, torch.tensor([1.0, 1.0]), 4)
    assert a[1] > 0, "a clean reply that loses one term still ranks above the wrong ones"


def test_per_term_pass_values():
    r = torch.tensor([[torch.nan, 0.0], [0.0, torch.nan]])
    a = rules.pass_(r, torch.tensor([1.0, 1.0]), 2, pass_value=[1.0, 0.0])
    assert a[0] > a[1]


@pytest.mark.parametrize("rule", ["zero", "average", "leave_out", "pass"])
def test_every_rule_rejects_a_ragged_batch(rule):
    with pytest.raises(ValueError):
        rules.RULES[rule](torch.zeros(7, 1), W1, 4)


@pytest.mark.parametrize("rule", ["zero", "average", "leave_out"])
def test_a_group_with_every_grade_missing_moves_nothing(rule):
    r = torch.tensor([[torch.nan], [torch.nan], [1.0], [0.0]])
    a = rules.RULES[rule](r, W1, 2)
    assert torch.equal(a[:2], torch.zeros(2))
    assert not torch.isnan(a).any()
