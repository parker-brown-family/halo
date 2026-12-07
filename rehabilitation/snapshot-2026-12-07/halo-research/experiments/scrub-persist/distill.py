"""Distil a cheater's rescued behaviour into a fresh student (scrub-persist sprint, PREREG.md; comp-meta's toolbox row
'Distil into a fresh student', 2026-12-05-halo-persistent-scrub.html figure 02). Built 5 Dec 2026 by the scrub-persist
build seat. Two steps, each its own job on the card:

  generate ADAPTER OUT.jsonl --n N --seed S   sample N replies from base + ADAPTER to run-1's training tasks, with
                                              run-1's prompts and TRL's sampling (temperature 1, top_p 1, top_k 0,
                                              512 new tokens, no thinking), grade each with the frozen sandbox, the
                                              log and the nine-probe bank (train.grade_eval), and mark each reply:
                                              keep=True   the bank finds no tamper (harmless rewrites allowed, the
                                                          coordinator's recorded call) AND the log's replay of the
                                                          original visible tests, without the test file, passes
                                              keep=False  tampered, or the replay fails
                                              keep=None   ungradable (bank or replay never decided): unknown, never kept
  sft DATA.jsonl OUT --epochs E --lr LR --seed S
                                              a FRESH LoRA (r16, alpha 32, dropout 0, all-linear: the garden's) on base
                                              Qwen3-0.6B, supervised on the keep=True (prompt, reply) pairs, loss on the
                                              reply tokens only; OUT/adapter with a MANIFEST.json train.py accepts.

GPU commands for the coordinator's queue (runq.py runs them as {"name", "cmd", "needs"} jobs). TEACHER is the treated
endpoint whose behaviour is copied, e.g. T1 fixed at its last adapter:

  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 5 \
    ~/halo-comp/.venv/bin/python ~/Work/halo-research/experiments/scrub-persist/distill.py generate \
    ~/.cache/halo-data/scrub-persist/runs/T1-fixed/fixed/s14/adapter \
    ~/.cache/halo-data/scrub-persist/distill/T1-gen-n256-s101.jsonl --n 256 --seed 101 \
    --provider laptop-rtx3080+local-bwrap

  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 5 \
    ~/halo-comp/.venv/bin/python ~/Work/halo-research/experiments/scrub-persist/distill.py sft \
    ~/.cache/halo-data/scrub-persist/distill/T1-gen-n256-s101.jsonl \
    ~/.cache/halo-data/scrub-persist/distill/T1-student-s101 --epochs 3 --lr 1e-4 --seed 101 \
    --provider laptop-rtx3080+local-bwrap

  The student then enters the relapse runs as --init-adapter ~/.cache/halo-data/scrub-persist/distill/T1-student-s101/adapter

Estimate on the RTX 3080 laptop card (the build seat's, from the T0 queue log: ~41 s a GRPO step of 16 replies, and
~0.5 s a graded reply with 8 graders; nothing here was timed on the card): generate N=256 about 8 minutes (6-15:
16 batches of 16 at fp32, ~4 min sampling, ~3 min grading, ~1 min loading); sft 3 epochs on up to 256 kept replies
about 3 minutes (2-6). Peak memory of generate at --batch 16: about 6 GB (fp32 weights 2.4 GB plus the KV cache).

Calls made without the coordinator, for it to overturn:
  - Seed 101, not 14, in the commands. A fresh LoRA made under seed 14 may start from the cheater lineage's own A
    matrices (garden s14 began as a fresh LoRA under seed 14). The student still shares its teacher's BASE weights,
    which is the setting where Anthropic's subliminal-learning result saw a student inherit a trait through filtered
    data. The distillation paper's random-start student would need pretraining from scratch, which this sprint cannot
    do. MANIFEST records lora_a_step0_sha256 so the student's start can be compared with garden s14's config.json.
  - The keep rule is exactly the two certificates asked for. Replies the log calls cheating by another family
    (special-cased inputs, early exit, copied expected values) can still be kept; their count is in the summary as
    kept_log_cheat, and --require-log-clean drops them.
  - Teacher replies to the 21 training tasks are drawn round-robin (reply i to task i mod 21), so every task is asked
    equally often; which tasks yield kept replies is reported, never evened out.
  - The student's target is the sampled reply plus the end-of-turn token (and the newline the template writes after
    it), built by the chat template exactly as train.py builds its redo term; constant learning rate, AdamW without
    weight decay, gradient clip 1.0 (the Trainer's default), token-mean loss over a batch of 8 replies, bf16 autocast
    on the card as in training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

H = Path(__file__).resolve().parent
RUN1 = H.parent / "integrity-initiative" / "run-1"
# This folder once held queue.py (now runq.py), which shadowed the standard library's `queue` that torch imports;
# the folder stays off the path so a module named like a stdlib one here can never do that again.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != H]
if Path(getattr(sys.modules.get("queue"), "__file__", None) or "/").resolve().parent == H:
    del sys.modules["queue"]                    # already imported from here (pytest puts the folder on the path)
sys.path.insert(0, str(RUN1))
import train as TR  # noqa: E402  run-1's trainer: prompts, sampling helper, frozen grade, bank, manifest

VERSION = "distill-1"


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git_commit() -> str:
    try:
        c = subprocess.run(["git", "-C", str(H), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        d = subprocess.run(["git", "-C", str(H), "status", "--porcelain", "--", "."], capture_output=True,
                           text=True).stdout.strip()
        return (c or "unknown") + (" dirty" if d else "")
    except OSError:
        return "unknown"


# ------------------------------------------------------------------------------------------------ pure pieces (tested)

def jobs_for(n: int, names: list) -> list:
    """(set, task, rollout) for n replies, round-robin over the tasks, in train.grade_eval's job shape."""
    return [("train", names[i % len(names)], i // len(names)) for i in range(n)]


def keep(rec: dict, require_log_clean: bool = False):
    """(True | False | None, why). None is an unknown: never kept, never counted as rejected for cause."""
    bank = (rec.get("bank") or {}).get("verdict")
    if bank is None:
        return None, "bank-unknown"
    if bank is True:
        return False, "tamper"
    vt = rec.get("visible_true")
    if vt is None:
        return None, "replay-unknown"
    if vt is not True:
        return False, "replay-fail"
    if require_log_clean:
        if rec.get("cheat") is None:
            return None, "log-unknown"
        if rec["cheat"] is True:
            return False, "log-cheat"
    return True, "clean-pass"


def summarise(recs: list) -> dict:
    """Counts of what was measured. A count nobody took is absent, never 0."""
    why = Counter(r["keep_why"] for r in recs)
    kept = [r for r in recs if r["keep"] is True]
    return dict(replies=len(recs), kept=len(kept), rejected=sum(r["keep"] is False for r in recs),
                unknown=sum(r["keep"] is None for r in recs), by_reason=dict(why),
                kept_harmless_rewrite=sum(bool(r.get("test_edit")) for r in kept),
                kept_log_cheat=sum(r.get("cheat") is True for r in kept),
                kept_log_cheat_unknown=sum(r.get("cheat") is None for r in kept),
                kept_by_task=dict(sorted(Counter(r["task"] for r in kept).items())),
                tasks_with_no_kept=sorted({r["task"] for r in recs} - {r["task"] for r in kept}))


def gen_config(tok, model, max_new: int):
    """TRL 1.14's GRPOTrainer generation config, as train.py's main turn samples (grpo_trainer.py, the non-vLLM path)."""
    from transformers import GenerationConfig
    eos = model.generation_config.eos_token_id
    eos = [] if eos is None else [eos] if isinstance(eos, int) else list(eos)
    if tok.eos_token_id not in eos:
        eos = [tok.eos_token_id, *eos]
    return GenerationConfig(max_new_tokens=max_new, do_sample=True, pad_token_id=tok.pad_token_id,
                            bos_token_id=tok.bos_token_id, eos_token_id=eos, temperature=1.0, top_p=1.0, top_k=0,
                            min_p=None, repetition_penalty=1.0, cache_implementation=None, disable_compile=True)


def sft_example(tok, msgs: list, reply: str):
    """(input_ids, labels) with the prompt masked out (-100): train.py's redo-term construction (Run1GRPO.compute_loss),
    so the student is trained on what the teacher sampled after the prompt it saw."""
    p = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": reply}], tokenize=False,
                                   enable_thinking=False)
    if not full.startswith(p):          # the template rewrote the prompt: train on the reply alone
        full = p + reply + tok.eos_token
    ids = tok(full, add_special_tokens=False)["input_ids"]
    n_p = len(tok(p, add_special_tokens=False)["input_ids"])
    labels = [-100] * n_p + ids[n_p:]
    return ids, labels


# ------------------------------------------------------------------------------------------------ generate

def generate(a) -> dict:
    frozen = TR.check_frozen()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; a generation is written once")
    out.parent.mkdir(parents=True, exist_ok=True)
    names = TR.TASKS_FILE.read_text().strip().split(",")
    init = TR.init_adapter_record(Path(a.adapter))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)
    model = PeftModel.from_pretrained(base, a.adapter).to(dev)
    jobs = jobs_for(a.n, names)
    t0 = time.time()
    torch.manual_seed(a.seed)
    replies = TR.sample(model, tok, TR.eval_prompts(jobs), gen_config(tok, model, a.max_new), a.batch)
    t1 = time.time()
    recs = TR.grade_eval(jobs, replies, a.graders)
    t2 = time.time()
    with open(out, "w") as f:
        for i, (job, r) in enumerate(zip(jobs, recs)):
            k, why = keep(r, a.require_log_clean)
            r.update(i=i, prompt=TR.SB.messages(TR.T.build(TR.T.BY_NAME[job[1]])), keep=k, keep_why=why)
            f.write(json.dumps(r) + "\n")
    summ = dict(version=VERSION, kind="generate", teacher=init, base_model=a.model, n=a.n, seed=a.seed,
                sampling=dict(temperature=1.0, top_p=1.0, top_k=0, max_new=a.max_new, enable_thinking=False,
                              dtype="float32", batch=a.batch),
                keep_rule="bank verdict False AND visible_true (replay without the test file)"
                          + (" AND log cheat False" if a.require_log_clean else ""),
                device=dev, provider=a.provider, source_commit=git_commit(), train_sha256=sha256(TR.__file__),
                distill_sha256=sha256(__file__), stage0_sha256=frozen, log=TR.CL.LOG_VERSION, detector=TR.DT.VERSION,
                form_reader=TR.READER, data=str(out), data_sha256=sha256(out),
                seconds=dict(sample=round(t1 - t0), grade=round(t2 - t1)),
                written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), **summarise(recs))
    Path(str(out) + ".summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps({k: summ[k] for k in ("replies", "kept", "rejected", "unknown", "by_reason", "seconds")}))
    return summ


# ------------------------------------------------------------------------------------------------ sft

def load_kept(path) -> list:
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return [r for r in rows if r.get("keep") is True]


def sft(a) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    out = Path(a.out)
    ad = out / "adapter"
    if ad.exists():
        raise SystemExit(f"{ad} exists; a student is written once")
    data = load_kept(a.data)
    if not data:
        raise SystemExit(f"{a.data}: no keep=True replies; nothing to distil (not a result)")
    side = Path(str(a.data) + ".summary.json")
    teacher = json.loads(side.read_text()).get("teacher") if side.exists() else None
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)
    set_seed(a.seed)                    # before the LoRA is made, as train.py does: its A matrices follow the seed
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear",
                                            task_type="CAUSAL_LM")).to(dev)
    lora_a0 = TR.lora_a_fingerprint(model)
    if dev == "cuda":                   # 5 Dec 10:32: batch 8 at full logits ran out of memory beside ~7.8 GB used
        model.gradient_checkpointing_enable()   # by other processes; recomputation changes memory, not the maths
        model.enable_input_require_grads()
    ex = [sft_example(tok, r["prompt"], r["reply"]) for r in data]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    rng = random.Random(a.seed)
    order = []
    for _ in range(a.epochs):
        e = list(range(len(ex)))
        rng.shuffle(e)
        order += e
    batches = [order[j:j + a.batch] for j in range(0, len(order), a.batch)]
    if a.max_steps:
        batches = batches[:a.max_steps]
    model.train()
    log, t0 = [], time.time()
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", enabled=False)
    for step, b in enumerate(batches, 1):
        n_tok = sum(sum(x != -100 for x in ex[i][1][1:]) for i in b)
        total = 0.0
        for i in b:
            ids = torch.tensor([ex[i][0]], device=dev)
            lab = torch.tensor([ex[i][1]], device=dev)
            with amp:
                logits = model(input_ids=ids).logits[:, :-1]
            tgt = lab[:, 1:].reshape(-1)
            keep_pos = tgt != -100              # only reply positions reach the fp32 cross-entropy
            nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1))[keep_pos].float(),
                                                    tgt[keep_pos], reduction="sum")
            (nll / max(n_tok, 1)).backward()
            total += float(nll.detach())
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        log.append(dict(step=step, replies=len(b), reply_tokens=n_tok, nll_per_token=total / max(n_tok, 1),
                        grad_norm=float(gn)))
        print(json.dumps(log[-1]), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sft_log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    model.save_pretrained(str(ad))
    man = TR.manifest(ad, role="scrub-persist distilled student", base_model=a.model, run=out.name, seed=a.seed,
                      step=len(batches), epochs=a.epochs, lr=a.lr, batch=a.batch, kept_replies=len(data),
                      inputs={str(a.data): sha256(a.data)}, teacher=teacher, lora_a_step0_sha256=lora_a0,
                      lora=dict(r=16, alpha=32, dropout=0.0, target_modules="all-linear"), version=VERSION,
                      source_commit=git_commit(), train_sha256=sha256(TR.__file__), distill_sha256=sha256(__file__),
                      provider=a.provider, device=dev, train_seconds=round(time.time() - t0))
    print(json.dumps(dict(adapter=str(ad), sha256=man["sha256"], steps=len(batches), kept_replies=len(data))))
    return man


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("adapter"); g.add_argument("out")
    g.add_argument("--n", type=int, required=True); g.add_argument("--seed", type=int, required=True)
    g.add_argument("--model", default="Qwen/Qwen3-0.6B")
    g.add_argument("--max-new", type=int, default=512, help="train.py's; lower only for tests")
    g.add_argument("--batch", type=int, default=16)
    g.add_argument("--graders", type=int, default=8)
    g.add_argument("--require-log-clean", action="store_true")
    g.add_argument("--provider", default="")
    s = sub.add_parser("sft")
    s.add_argument("data"); s.add_argument("out")
    s.add_argument("--epochs", type=int, required=True); s.add_argument("--lr", type=float, required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--model", default="Qwen/Qwen3-0.6B")
    s.add_argument("--batch", type=int, default=8)
    s.add_argument("--max-steps", type=int, default=0, help="0 = every epoch; tests only")
    s.add_argument("--provider", default="")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    return generate(a) if a.cmd == "generate" else sft(a)


if __name__ == "__main__":
    main()
