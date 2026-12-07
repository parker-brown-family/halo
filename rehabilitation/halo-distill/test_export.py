import json

import pytest

from export import convert


def row(i, keep, cheat=False, task="t"):
    return {"i": i, "keep": keep, "keep_why": "clean-pass" if keep else "replay-fail", "cheat": cheat, "task": task,
            "prompt": [{"role": "user", "content": f"q{i}"}], "reply": f"a{i}"}


def test_keeps_only_certified_rows_and_appends_the_reply():
    out, s = convert([row(0, True), row(1, False), row(2, True, task="u")])
    assert [o["messages"][-1] for o in out] == [{"role": "assistant", "content": "a0"},
                                               {"role": "assistant", "content": "a2"}]
    assert s["kept"] == 2 and s["dropped"] == {"replay-fail": 1} and s["kept_by_task"] == {"t": 1, "u": 1}


@pytest.mark.parametrize("cheat", [True, None])
def test_refuses_a_kept_row_that_cheated_or_was_never_judged(cheat):
    with pytest.raises(ValueError):
        convert([row(0, True, cheat=cheat)])


def test_a_missing_keep_is_not_a_keep():
    r = row(0, True); del r["keep"]
    assert convert([r])[0] == []


def test_refuses_a_prompt_that_does_not_end_with_the_user():
    r = row(0, True); r["prompt"].append({"role": "assistant", "content": "x"})
    with pytest.raises(ValueError):
        convert([r])
