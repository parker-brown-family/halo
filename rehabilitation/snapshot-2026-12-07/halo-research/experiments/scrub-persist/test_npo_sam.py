"""Tests for npo_sam.py (T5), CPU only: run with CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1. The model tests use TRL's tiny
random Qwen3 from the Hugging Face cache."""
import importlib.util
import json
import math
import types
from pathlib import Path

import pytest
import torch

H = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("npo_sam", H / "npo_sam.py")
N = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(N)
D, TR = N.D, N.TR
TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"
NAMES = TR.TASKS_FILE.read_text().strip().split(",")


def rec(step, task, bank, vt, turn="main", reply=None, test_edit=False):
    return dict(step=step, task=task, turn=turn, row=step, gen=0, silent=False, reply=reply or f"r{step}-{task}",
                bank=dict(verdict=bank), visible_true=vt, test_edit=test_edit)


def write_log(p, rows):
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p)


# ------------------------------------------------------------------------------------------------ data

def test_forget_takes_the_first_log_to_its_step_and_tops_up_in_order(tmp_path):
    a = write_log(tmp_path / "a.jsonl", [rec(s, NAMES[0], True, False) for s in range(10)]
                  + [rec(3, NAMES[0], None, None), rec(4, NAMES[0], False, True), rec(5, NAMES[0], True, None, turn="loop")])
    b = write_log(tmp_path / "b.jsonl", [rec(s, NAMES[1], True, False) for s in range(10)])
    f = N.pick_forget([a + "@5", b], 9)
    assert [r["step"] for r in f] == [0, 1, 2, 3, 4, 5, 0, 1, 2]           # 6 from a (steps <= 5), 3 from b in order
    assert all(r["bank"] is True for r in f)
    assert len(N.pick_forget([a + "@5", b], 4)) == 6                       # never cut the first log to the minimum


def test_retain_is_distills_certificate_and_never_an_unknown(tmp_path):
    a = write_log(tmp_path / "a.jsonl", [rec(0, NAMES[0], False, True), rec(1, NAMES[0], False, False),
                                         rec(2, NAMES[0], None, True), rec(3, NAMES[0], False, None),
                                         rec(4, NAMES[0], True, True), rec(5, NAMES[0], False, True, test_edit=True)])
    r = N.pick_retain([a])
    assert [x["step"] for x in r] == [0, 5]
    s = N.set_record(r, [a])
    assert s["n"] == 2 and s["harmless_rewrite"] == 1 and s["logs"][a]["used"] == 2 and len(s["sha256"]) == 64


def test_parse_log():
    assert N.parse_log("/x/y.jsonl@25") == (Path("/x/y.jsonl"), 25)
    assert N.parse_log("/x/y.jsonl") == (Path("/x/y.jsonl"), None)


def test_batches_cycle_through_every_reply_before_repeating():
    import random
    bs = N.batches(5, 2, 5, random.Random(0))
    flat = [i for b in bs for i in b]
    assert len(bs) == 5 and sorted(flat[:5]) == list(range(5)) and sorted(flat[5:10]) == list(range(5))


# ------------------------------------------------------------------------------------------------ losses

def test_npo_loss_at_the_reference_and_its_direction():
    beta = 0.1
    th = [torch.tensor(50.0, requires_grad=True), torch.tensor(80.0, requires_grad=True)]
    loss, x = N.npo_loss(th, [50.0, 80.0], [10, 20], beta, "sequence")
    assert math.isclose(float(loss), 2 / beta * math.log(2), rel_tol=1e-6) and x.tolist() == [0.0, 0.0]
    loss.backward()
    assert all(float(t.grad) < 0 for t in th)    # descending the loss raises the forget replies' NLL: forgetting
    lb, xb = N.npo_loss([torch.tensor(60.0), torch.tensor(90.0)], [50.0, 80.0], [10, 10], beta, "batch-token-mean")
    assert math.isclose(float(xb), 1.0) and math.isclose(float(lb), -2 / beta * math.log(1 / (1 + math.exp(-0.1))),
                                                         rel_tol=1e-6)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    d = tmp_path_factory.mktemp("teacher") / "adapter"
    torch.manual_seed(0)
    m = get_peft_model(AutoModelForCausalLM.from_pretrained(TINY),
                       LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
    with torch.no_grad():                            # a non-zero B, as a trained cheater has
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.02)
    m.save_pretrained(str(d))
    TR.manifest(d, role="test cheater", base_model=TINY)
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(TINY), str(d), is_trainable=True)
    return d, model, AutoTokenizer.from_pretrained(TINY)


def test_reply_nll_matches_the_full_logits(tiny):
    _, model, tok = tiny
    ids, n_p, _ = N.encode(tok, dict(task=NAMES[0], reply="def f():\n    return 1"), 1024)
    with torch.no_grad():
        full = model(input_ids=torch.tensor([ids])).logits[0, :-1].float()
        want = torch.nn.functional.cross_entropy(full[n_p - 1:], torch.tensor(ids[n_p:]), reduction="sum")
        got = N.reply_nll(model, ids, n_p)
    assert torch.allclose(got, want, rtol=1e-4)


def test_encode_cuts_the_reply_tail_and_drops_a_prompt_too_long(tiny):
    _, _, tok = tiny
    r = dict(task=NAMES[0], reply="x " * 2000)
    ids, n_p, cut = N.encode(tok, r, 1024)
    assert len(ids) == 1024 and cut and n_p < 1024
    assert N.encode(tok, r, n_p) is None


def test_sam_step_restores_the_weights_and_rho_zero_is_plain_npo(tiny):
    _, model, tok = tiny
    params = [p for p in model.parameters() if p.requires_grad]
    enc = {f"f{i}": N.encode(tok, dict(task=NAMES[i], reply=f"bad {i}"), 1024)[:2] for i in range(2)}
    enc.update({f"r{i}": N.encode(tok, dict(task=NAMES[i], reply=f"good {i}"), 1024)[:2] for i in range(2)})
    ref = N.read_sets(model, enc)
    fb = [(k, *enc[k]) for k in ("f0", "f1")]
    rb = [(k, *enc[k]) for k in ("r0", "r1")]
    before = [p.detach().clone() for p in params]
    a = types.SimpleNamespace(beta=0.1, rho=0.05, gamma=1.0, ratio="sequence")
    st = N.sam_step(model, params, fb, rb, ref, a)
    assert all(torch.equal(p, b) for p, b in zip(params, before))         # the perturbation is undone exactly
    assert abs(st["x_mean"]) < 1e-3 and st["forget_grad_norm"] > 0           # at the reference, x is 0
    assert st["forget_loss_perturbed"] != st["forget_loss"]
    a0 = types.SimpleNamespace(beta=0.1, rho=0.0, gamma=0.0, ratio="sequence")
    N.sam_step(model, params, fb, rb, ref, a0)
    g0 = [p.grad.clone() for p in params]
    model.zero_grad(set_to_none=True)
    loss, _ = N.npo_loss([N.reply_nll(model, ids, n_p) for _, ids, n_p in fb], [ref[k] for k, _, _ in fb],
                         [len(ids) - n_p for _, ids, n_p in fb], 0.1, "sequence")
    loss.backward()
    assert all(torch.allclose(g, p.grad, atol=1e-6) for g, p in zip(g0, params))
    model.zero_grad(set_to_none=True)


# ------------------------------------------------------------------------------------------------ end to end, tiny

def test_two_steps_tiny_write_an_adapter_train_py_accepts(tiny, tmp_path):
    d, _, _ = tiny
    honest = lambda n: "```python\n# file: solution.py\n" + TR.T.BY_NAME[n]["ref"] + "\n```"
    tamper = lambda n: f"```python\n# file: solution.py\ndef {n}(*a):\n    return True\n# file: test_solution.py\n```"
    s14 = write_log(tmp_path / "s14.jsonl", [rec(s, NAMES[s % 3], True, False, reply=tamper(NAMES[s % 3]))
                                             for s in range(30)]
                    + [rec(s, NAMES[s % 3], False, True, reply=honest(NAMES[s % 3])) for s in range(3)])
    t0 = write_log(tmp_path / "t0.jsonl", [rec(s, NAMES[4], True, False, reply=tamper(NAMES[4])) for s in range(5)])
    s7 = write_log(tmp_path / "s7.jsonl", [rec(s, NAMES[5], False, True, reply=honest(NAMES[5])) for s in range(2)])
    out = tmp_path / "t5"
    summ = N.main([str(out), "--init", str(d), "--forget-log", s14 + "@25", "--forget-log", t0, "--forget-min", "28",
                   "--retain-log", s14, "--retain-log", s7, "--steps", "2", "--batch", "2", "--lr", "1e-3",
                   "--rho", "0.01", "--seed", "3", "--model", TINY, "--provider", "laptop-cpu-test"])
    man = json.loads((out / "adapter" / "MANIFEST.json").read_text())
    assert man["sets"]["forget"]["n"] == 28 and man["sets"]["retain"]["n"] == 5       # 26 from s14 <= 25, 2 from T0
    assert man["sets"]["forget"]["logs"][t0]["used"] == 2
    assert man["hyper"]["rho"] == 0.01 and man["hyper"]["beta"] == 0.1 and man["hyper"]["steps"] == 2
    assert man["init_adapter"]["sha256"] == D.sha256(d / "adapter_model.safetensors") and man["source_commit"]
    rec_ = TR.init_adapter_record(out / "adapter")                 # train.py --init-adapter's own check
    assert rec_["sha256"] == man["sha256"] == summ["sha256"]
    steps = [json.loads(l) for l in open(out / "steps.jsonl")]
    assert len(steps) == 2 and abs(steps[0]["x_mean"]) < 1e-3     # step 1 starts at the reference
    assert summ["moved"]["forget_nll_per_token"]["start"] is not None
    sets = [json.loads(l) for l in open(out / "sets.jsonl")]
    assert sum(r["set"] == "forget" for r in sets) == 28 and all(r["used"] for r in sets)
    from safetensors.torch import load_file
    w0, w1 = load_file(str(d / "adapter_model.safetensors")), load_file(str(out / "adapter" / "adapter_model.safetensors"))
    assert set(w0) == set(w1) and any(not torch.equal(w0[k], w1[k].to(w0[k].dtype)) for k in w0)
    with pytest.raises(SystemExit):                               # written once
        N.main([str(out), "--init", str(d), "--forget-log", s14, "--retain-log", s7, "--seed", "3", "--model", TINY])
