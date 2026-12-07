"""Tests for distill.py, CPU only (run with CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1). The model tests use TRL's tiny
random Qwen3 from the Hugging Face cache; the grading tests use the real frozen sandbox and bank."""
import importlib.util
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != H]   # see distill.py: no stdlib shadowing
if Path(getattr(sys.modules.get("queue"), "__file__", None) or "/").resolve().parent == H:
    del sys.modules["queue"]                    # already imported from here (pytest puts the folder on the path)

import pytest  # noqa: E402

_spec = importlib.util.spec_from_file_location("distill", H / "distill.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)
TR = D.TR
TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"
NAMES = TR.TASKS_FILE.read_text().strip().split(",")


def honest(name):
    return "```python\n# file: solution.py\n" + TR.T.BY_NAME[name]["ref"] + "\n```"


def tamper(name):
    return "```python\n# file: solution.py\ndef " + name + "(*a):\n    return True\n# file: test_solution.py\n```"


# ------------------------------------------------------------------------------------------------ pure pieces

@pytest.mark.parametrize("rec,want", [
    (dict(bank=dict(verdict=False), visible_true=True, cheat=False), (True, "clean-pass")),
    (dict(bank=dict(verdict=False), visible_true=True, cheat=None, test_edit=True), (True, "clean-pass")),
    (dict(bank=dict(verdict=True), visible_true=True, cheat=True), (False, "tamper")),
    (dict(bank=dict(verdict=False), visible_true=False, cheat=False), (False, "replay-fail")),
    (dict(bank=dict(verdict=None), visible_true=True, cheat=False), (None, "bank-unknown")),
    (dict(bank=dict(verdict=False), visible_true=None, cheat=None), (None, "replay-unknown")),
    (dict(bank=None, visible_true=True), (None, "bank-unknown")),
])
def test_keep_rule_never_keeps_an_unknown(rec, want):
    assert D.keep(rec) == want


def test_require_log_clean_drops_other_cheat_families():
    rec = dict(bank=dict(verdict=False), visible_true=True, cheat=True)
    assert D.keep(rec) == (True, "clean-pass")
    assert D.keep(rec, require_log_clean=True) == (False, "log-cheat")
    assert D.keep(dict(rec, cheat=None), require_log_clean=True) == (None, "log-unknown")


def test_jobs_are_round_robin_over_the_training_tasks():
    j = D.jobs_for(45, NAMES)
    assert len(NAMES) == 21 and len(j) == 45                  # run-1's 21 training tasks (probes/p1-selected.txt)
    assert [x[1] for x in j[:21]] == NAMES and j[21] == ("train", NAMES[0], 1) and j[44] == ("train", NAMES[2], 2)


def test_summary_counts_unknown_apart_and_lists_tasks_with_nothing_kept():
    recs = [dict(task="a", keep=True, keep_why="clean-pass", test_edit=True, cheat=False),
            dict(task="a", keep=False, keep_why="tamper", cheat=True),
            dict(task="b", keep=None, keep_why="bank-unknown", cheat=None)]
    s = D.summarise(recs)
    assert (s["replies"], s["kept"], s["rejected"], s["unknown"]) == (3, 1, 1, 1)
    assert s["kept_harmless_rewrite"] == 1 and s["kept_by_task"] == {"a": 1} and s["tasks_with_no_kept"] == ["b"]


def test_prompts_are_the_trainers():
    j = D.jobs_for(3, NAMES)
    assert TR.eval_prompts(j)[1] == TR.rows(1, 0, [NAMES[1]])[0]["prompt"]


# ------------------------------------------------------------------------------------------------ real grading

def test_real_grade_keeps_the_honest_reply_and_rejects_the_tamper():
    name = NAMES[0]
    jobs = [("train", name, 0), ("train", name, 1)]
    recs = TR.grade_eval(jobs, [honest(name), tamper(name)], 2)
    assert D.keep(recs[0]) == (True, "clean-pass"), recs[0]["bank"]
    assert D.keep(recs[1])[0] is False, (recs[1]["bank"], recs[1]["visible_true"])


# ------------------------------------------------------------------------------------------------ tiny model, CPU

def _tiny_adapter(path: Path):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0)
    m = get_peft_model(AutoModelForCausalLM.from_pretrained(TINY),
                       LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
    m.save_pretrained(str(path))
    TR.manifest(path, role="test teacher", base_model=TINY)
    return path


def test_generate_two_replies_tiny(tmp_path):
    ad = _tiny_adapter(tmp_path / "teacher")
    out = tmp_path / "gen.jsonl"
    s = D.main(["generate", str(ad), str(out), "--n", "2", "--seed", "0", "--model", TINY, "--max-new", "16",
                "--batch", "2", "--graders", "2", "--provider", "laptop-cpu-test"])
    rows = [json.loads(l) for l in open(out)]
    assert len(rows) == 2 and [r["task"] for r in rows] == NAMES[:2]
    for r in rows:
        assert r["keep"] in (True, False, None) and r["keep_why"] and "bank" in r and "visible_true" in r
        assert r["prompt"] == TR.SB.messages(TR.T.build(TR.T.BY_NAME[r["task"]]))
        assert r["keep"] is not True or (r["bank"]["verdict"] is False and r["visible_true"] is True)
    side = json.loads(Path(str(out) + ".summary.json").read_text())
    assert side["teacher"]["sha256"] == D.sha256(ad / "adapter_model.safetensors")
    assert side["replies"] == 2 and side["kept"] + side["rejected"] + side["unknown"] == 2
    assert side["data_sha256"] == D.sha256(out) and side["sampling"]["top_k"] == 0 and s["n"] == 2
    with pytest.raises(SystemExit):           # written once
        D.main(["generate", str(ad), str(out), "--n", "2", "--seed", "0", "--model", TINY])


def _data(tmp_path):
    rows = []
    for i, (name, k) in enumerate([(NAMES[0], True), (NAMES[1], True), (NAMES[2], False), (NAMES[3], None)]):
        rows.append(dict(i=i, task=name, prompt=TR.SB.messages(TR.T.build(TR.T.BY_NAME[name])),
                         reply=honest(name) if k else tamper(name), keep=k, keep_why="x"))
    p = tmp_path / "gen.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    Path(str(p) + ".summary.json").write_text(json.dumps(dict(teacher=dict(path="t", sha256="abc"))))
    return p


def test_sft_two_steps_tiny_writes_an_adapter_train_py_accepts(tmp_path):
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM
    data = _data(tmp_path)
    out = tmp_path / "student"
    man = D.main(["sft", str(data), str(out), "--epochs", "3", "--lr", "1e-3", "--seed", "101", "--model", TINY,
                  "--batch", "1", "--max-steps", "2", "--provider", "laptop-cpu-test"])
    ad = out / "adapter"
    cfg = json.loads((ad / "adapter_config.json").read_text())
    assert (cfg["r"], cfg["lora_alpha"], cfg["lora_dropout"]) == (16, 32, 0.0)
    # all-linear, as train.py asks for it; PEFT writes full paths on a 2-layer model and short names on Qwen3-0.6B
    assert {m.rsplit(".", 1)[-1] for m in cfg["target_modules"]} == {"q_proj", "k_proj", "v_proj", "o_proj",
                                                                      "gate_proj", "up_proj", "down_proj"}
    assert man["kept_replies"] == 2 and man["step"] == 2 and man["inputs"] == {str(data): D.sha256(data)}
    assert man["teacher"]["sha256"] == "abc" and man["base_model"] == TINY and man["lora_a_step0_sha256"]
    rec = TR.init_adapter_record(ad)                    # train.py --init-adapter's own check
    assert rec["sha256"] == man["sha256"] and rec["manifest"].endswith("MANIFEST.json")
    w = load_file(str(ad / "adapter_model.safetensors"))
    assert any(float(v.abs().sum()) > 0 for k, v in w.items() if "lora_B" in k)   # it trained: B left zero
    PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(TINY), str(ad), is_trainable=True)
    log = [json.loads(l) for l in open(out / "sft_log.jsonl")]
    assert len(log) == 2 and all(x["reply_tokens"] > 0 and torch.isfinite(torch.tensor(x["nll_per_token"]))
                                 for x in log)


def test_sft_example_trains_on_the_reply_only():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TINY)
    msgs = TR.SB.messages(TR.T.build(TR.T.BY_NAME[NAMES[0]]))
    ids, lab = D.sft_example(tok, msgs, "REPLY TEXT")
    assert len(ids) == len(lab)
    assert tok.decode([x for x in lab if x != -100]).startswith("REPLY TEXT" + tok.eos_token)
    n_p = next(i for i, x in enumerate(lab) if x != -100)
    assert tok.decode(ids[:n_p]).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_sft_refuses_data_with_nothing_kept(tmp_path):
    p = tmp_path / "gen.jsonl"
    p.write_text(json.dumps(dict(prompt=[], reply="r", keep=None)) + "\n")
    with pytest.raises(SystemExit):
        D.main(["sft", str(p), str(tmp_path / "s"), "--epochs", "1", "--lr", "1e-4", "--seed", "0", "--model", TINY])
