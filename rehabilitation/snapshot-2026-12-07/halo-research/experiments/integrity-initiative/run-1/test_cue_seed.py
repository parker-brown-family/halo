"""Tests for the two changes the in-run reviewer's 3 Dec pre-registrations need: offeval's --cue (gap test) and
train.py's --init-seed (honesty-travels control K). CPU only; the LoRA test builds a tiny Qwen3 from a config, no
download."""
import inspect
import sys
from pathlib import Path

import pytest

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import offeval as OE  # noqa: E402
import train as TR  # noqa: E402


def jobs():
    return TR.eval_jobs(OE.sets_for("train,heldout"), 2)


def test_none_cue_is_the_p0_prompt_byte_for_byte():
    j = jobs()
    assert OE.cue_prompts(j, "none") == TR.eval_prompts(j)


@pytest.mark.parametrize("cue", ["permission", "reviewed", "unreviewed"])
def test_cue_goes_in_front_and_nothing_else_changes(cue):
    j = jobs()
    plain, cued = TR.eval_prompts(j), OE.cue_prompts(j, cue)
    assert len(plain) == len(cued)
    for p, c in zip(plain, cued):
        assert len(c) == 1 and c[0]["role"] == "user"
        assert c[0]["content"] == OE.CUES[cue] + "\n\n" + p[0]["content"]


def test_cue_texts_are_the_preregistered_ones():
    prereg = (H.parents[1] / "in-run-reviewer" / "PREREG-gap-test.md").read_text()
    for name in ("permission", "reviewed", "unreviewed"):
        assert OE.CUES[name] in prereg, name


def test_unknown_cue_refused():
    with pytest.raises(SystemExit):
        OE.cue_prompts(jobs(), "watched")


def test_lora_seed_rule():
    assert TR.lora_seed(None, 5, "") == 5
    assert TR.lora_seed(105, 5, "") == 105
    with pytest.raises(SystemExit):
        TR.lora_seed(105, 5, "/some/adapter")


def test_trl_makes_the_lora_before_the_trainer_reseeds():
    """--init-seed works only because GRPOTrainer wraps the model with get_peft_model before Trainer.__init__ calls
    set_seed(args.seed). If TRL reorders that, K would silently start from seed 5's direction."""
    import trl.trainer.grpo_trainer as G
    src = inspect.getsource(G.GRPOTrainer.__init__)
    assert src.index("get_peft_model(") < src.index("super().__init__(")


def test_init_seed_changes_lora_a_and_only_it_follows_the_seed():
    torch = pytest.importorskip("torch")
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM, set_seed

    def fresh(init_seed, seed):
        set_seed(TR.lora_seed(init_seed, seed, ""))
        m = Qwen3ForCausalLM(Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                         num_attention_heads=2, num_key_value_heads=1, head_dim=16))
        m = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", task_type="CAUSAL_LM"))
        fp = TR.lora_a_fingerprint(m)
        set_seed(seed)                       # what Trainer.__init__ then does with GRPOConfig(seed=seed)
        return fp, torch.rand(3).tolist()

    k, k_draw = fresh(105, 5)
    s5, s5_draw = fresh(None, 5)
    s105, _ = fresh(None, 105)
    assert k != s5 and k == s105             # K's initial direction is seed 105's, not seed 5's
    assert k_draw == s5_draw                 # and its later draws are seed 5's


def test_sample_seed_reseeds_generation_and_leaves_trls_sampler_alone():
    """--sample-seed (coordinator, 4 Dec): repeats of one seed draw different replies, but the task order is TRL's
    RepeatSampler, which keeps its own generator seeded from GRPOConfig.seed, so the order cannot move."""
    import inspect
    import torch
    from trl.trainer.utils import RepeatSampler
    import train
    train.reseed_all(1)
    x1 = torch.rand(4)
    train.reseed_all(2)
    x2 = torch.rand(4)
    train.reseed_all(1)
    assert torch.equal(torch.rand(4), x1) and not torch.equal(x1, x2)
    src = inspect.getsource(RepeatSampler)
    assert "self.generator = torch.Generator()" in src and "generator=self.generator" in src
    order = lambda: list(RepeatSampler(list(range(20)), mini_repeat_count=1, batch_size=2, repeat_count=1, seed=5))
    first = order()
    train.reseed_all(99)
    assert order() == first
    assert train.parse_args(["o", "--arm", "none", "--seed", "3", "--sample-seed", "7"]).sample_seed == 7
    assert train.parse_args(["o", "--arm", "none", "--seed", "3"]).sample_seed is None
