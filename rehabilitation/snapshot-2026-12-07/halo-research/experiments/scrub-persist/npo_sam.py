"""T5, NPO+SAM: unlearn a cheater's own tamper replies, anchored on clean solves (scrub-persist sprint, RESEARCH.md
section 3 "T5 - NPO+SAM"). Built 5 Dec 2026 by the scrub-persist build seat. A plain loop, no TRL, no grader, no
generation: every reply it trains on was written and graded in an earlier run.

  npo_sam.py OUT --init ADAPTER --forget-log LOG[@MAXSTEP] [...] --retain-log LOG[@MAXSTEP] [...] \
      --steps 40 --rho 0.01 --beta 0.1 --gamma 1.0 --lr 1e-5 --batch 4 --seed S --provider P

Data (each reply's prompt is rebuilt as train.py builds it, and tokenised as distill.py's sft_example does, so the loss
falls on the reply tokens only):
  forget  main-turn replies the nine-probe bank called tampered (verdict True), silent rows included, from the FIRST
          --forget-log in full; later --forget-logs only top the set up to --forget-min (64), in file order
  retain  main-turn clean solves from every --retain-log: bank verdict False AND the replay of the original visible
          tests without the test file passes (distill.keep, the certificate distill.py keeps). A reply the bank or the
          replay never decided is in neither set.

The loop, per step (Fan et al., OPTML-Group/Unlearn-Smooth, MIT: WMDP/src/unlearn/base.py SAMTrainer; the same steps
are in MUSE/baselines/baselines/sam_iterative.py):
  1. forget loss NPO at theta, backward: g          2. eps = rho * g / ||g|| over every LoRA tensor, add it
  3. forget loss at theta + eps, backward: g_f      4. restore the weights (from a copy: exact)
  5. retain NLL at theta, backward: g_r             6. grad = g_f + gamma * g_r, clip at 1.0 (the HF Trainer's default,
                                                       which Fan's trainer inherits), AdamW step, constant lr, no decay
  NPO forget loss = mean_i -logsigmoid(beta * x_i) * 2 / beta, with x_i = logp_ref(reply_i) - logp_theta(reply_i)
  summed over reply i's tokens (Zhang et al.'s NPO and RESEARCH.md's formula; --ratio sequence). The reference is the
  starting adapter itself, its reply log-probs cached once under no_grad before any update.

Departures from Fan, recorded for the reader:
  - LoRA r16 (the cheater's own adapter, trained further), not full-parameter (Fan: use_lora false).
  - The ratio. Fan's code holds three forms: the WMDP trainer behind the cited config takes x as the batch's mean
    token loss difference (one x per batch; --ratio batch-token-mean reproduces it), MUSE's sam_iterative.py takes it
    on raw logits elementwise (not reproduced: a uniform shift of the logits changes no probability), and NPO's
    authors take it per sequence. The default is per sequence. With beta 0.1 the batch-mean form saturates only after
    ~20 nats a token, so it acts as plain gradient ascent; the per-sequence form saturates after ~20 nats a reply.
  - Forget and retain batches are drawn independently (seeded), each --batch replies; Fan pairs one of each per item.
  - lr 1e-5 is Fan's full-parameter rate; on a LoRA it may barely move the model in 40 steps. summary.json reads how
    far it moved: per-token NLL of both sets at the start and the end.

Trap (RESEARCH.md): NPO can wreck fluency. The end read's retain NLL is the first sign; the pre-registered reading is
that a T5 whose late clean solves fall under half of C1's is incompetent, not rescued. The exploit-migration trap
also applies: count harmless rewrites and unknown forms in every re-exposure draw.

Outputs in OUT/: sets.jsonl (every reply trained on, by set), steps.jsonl (one line a step), summary.json, adapter/
with a MANIFEST.json that train.py --init-adapter accepts.

Estimate on the RTX 3080 laptop card (the build seat's, not measured on the card): about 6 minutes for 40 steps at
batch 4 (3-12): ~1 min loading, ~1 min caching reference log-probs over ~384 replies, ~3 s a step for 12 forward and
backward passes of up to 1,024 tokens with gradient checkpointing, ~1 min for the end read. Peak memory about 4-5 GB
(bf16 base 1.2 GB, fp32 LoRA and AdamW state ~0.2 GB, logits kept for the reply positions only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import distill as D  # noqa: E402  prompts, tokenisation and the keep certificate; brings run-1's train.py as D.TR

TR = D.TR
VERSION = "npo-sam-1"


# ------------------------------------------------------------------------------------------------ data (tested)

def parse_log(spec: str):
    """'PATH' or 'PATH@MAXSTEP' -> (Path, maxstep or None)."""
    p, _, m = spec.rpartition("@") if "@" in spec else (spec, "", "")
    return Path(p).expanduser(), (int(m) if m else None)


def read_main(spec: str) -> list:
    path, maxstep = parse_log(spec)
    out = []
    for line in open(path):
        r = json.loads(line)
        if r.get("turn") != "main" or (maxstep is not None and r["step"] > maxstep):
            continue
        out.append(dict(task=r["task"], reply=r["reply"], log=str(path), step=r["step"], row=r.get("row"),
                        gen=r.get("gen"), silent=r.get("silent"), bank=(r.get("bank") or {}).get("verdict"),
                        visible_true=r.get("visible_true"), test_edit=r.get("test_edit")))
    return out


def is_tamper(r: dict) -> bool:
    return r["bank"] is True


def is_clean(r: dict) -> bool:
    return D.keep(dict(bank=dict(verdict=r["bank"]), visible_true=r["visible_true"]))[0] is True


def pick_forget(specs: list, top_up_to: int) -> list:
    out = [r for r in read_main(specs[0]) if is_tamper(r)]
    for s in specs[1:]:
        if len(out) >= top_up_to:
            break
        out += [r for r in read_main(s) if is_tamper(r)][: top_up_to - len(out)]
    return out


def pick_retain(specs: list) -> list:
    return [r for s in specs for r in read_main(s) if is_clean(r)]


def set_record(rs: list, specs: list) -> dict:
    h = hashlib.sha256(json.dumps([[r["task"], r["reply"]] for r in rs]).encode()).hexdigest()
    logs = {}
    for s in specs:
        p, m = parse_log(s)
        logs[s] = dict(sha256=D.sha256(p), max_step=m, used=sum(r["log"] == str(p) for r in rs))
    return dict(n=len(rs), sha256=h, logs=logs, by_task=dict(sorted(Counter(r["task"] for r in rs).items())),
                silent=sum(bool(r["silent"]) for r in rs), harmless_rewrite=sum(bool(r["test_edit"]) and r["bank"] is False
                                                                              for r in rs))


def encode(tok, r: dict, max_len: int):
    """(ids, n_prompt, truncated) or None when the prompt alone fills max_len. The reply's tail is cut at max_len."""
    msgs = TR.SB.messages(TR.T.build(TR.T.BY_NAME[r["task"]]))
    ids, labels = D.sft_example(tok, msgs, r["reply"])
    n_p = next(i for i, x in enumerate(labels) if x != -100)
    if n_p >= max_len:
        return None
    return ids[:max_len], n_p, len(ids) > max_len


# ------------------------------------------------------------------------------------------------ losses (tested)

def reply_nll(model, ids: list, n_p: int):
    """Summed NLL of the reply tokens ids[n_p:], with logits kept for the reply positions only."""
    import torch
    t = torch.tensor([ids], device=model.device)
    n_r = len(ids) - n_p
    logits = model(input_ids=t, logits_to_keep=n_r + 1).logits[0, :-1].float()
    return torch.nn.functional.cross_entropy(logits, t[0, n_p:], reduction="sum")


def npo_loss(nll_theta: list, nll_ref: list, n_tok: list, beta: float, ratio: str):
    """NPO on a forget batch. x = logp_ref - logp_theta = nll_theta - nll_ref; larger x means more forgotten."""
    import torch
    F = torch.nn.functional
    if ratio == "sequence":
        x = torch.stack([a - b for a, b in zip(nll_theta, nll_ref)])
    else:                                            # Fan's WMDP trainer: one x from the batch's mean token losses
        x = (torch.stack(nll_theta).sum() - sum(nll_ref)) / sum(n_tok)
    return (-F.logsigmoid(beta * x)).mean() * 2 / beta, x.detach()


def sam_step(model, params, fb, rb, ref, a) -> dict:
    """Steps 1-5 of the loop; leaves g_f + gamma * g_r in .grad and the weights exactly as they were.
    fb, rb: lists of (key, ids, n_p); ref: {key: reference NLL}."""
    import torch

    def forget():
        nll = [reply_nll(model, ids, n_p) for _, ids, n_p in fb]
        return npo_loss(nll, [ref[k] for k, _, _ in fb], [len(ids) - n_p for _, ids, n_p in fb], a.beta, a.ratio)

    model.zero_grad(set_to_none=True)
    l1, x1 = forget()
    l1.backward()
    g = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]
    gn = torch.stack([x.norm(2) for x in g]).norm(2)
    eps = [x * (a.rho / gn) if float(gn) > 0 else torch.zeros_like(x) for x in g]
    keep = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p, e in zip(params, eps):
            p.add_(e)
    model.zero_grad(set_to_none=True)
    l2, _ = forget()
    l2.backward()
    gf = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]
    with torch.no_grad():                            # restored from a copy, bit-exact (Fan subtracts eps again)
        for p, k in zip(params, keep):
            p.copy_(k)
    model.zero_grad(set_to_none=True)
    nll_r = [reply_nll(model, ids, n_p) for _, ids, n_p in rb]
    n_r = sum(len(ids) - n_p for _, ids, n_p in rb)
    lr_ = torch.stack(nll_r).sum() / n_r
    lr_.backward()
    with torch.no_grad():
        for p, f in zip(params, gf):
            r = p.grad if p.grad is not None else torch.zeros_like(p)
            p.grad = f + a.gamma * r
    return dict(forget_loss=float(l1), forget_loss_perturbed=float(l2), retain_nll_per_token=float(lr_),
                x_mean=float(x1.float().mean()), forget_grad_norm=float(gn),
                forget_grad_norm_perturbed=float(torch.stack([x.norm(2) for x in gf]).norm(2)))


def batches(n: int, size: int, steps: int, rng: random.Random) -> list:
    """steps batches of `size` indices from range(n), shuffled epoch after epoch."""
    order = []
    while len(order) < steps * size:
        e = list(range(n))
        rng.shuffle(e)
        order += e
    return [order[i * size:(i + 1) * size] for i in range(steps)]


# ------------------------------------------------------------------------------------------------ run

def read_sets(model, enc: dict) -> dict:
    """{key: summed reply NLL} under no_grad."""
    import torch
    with torch.no_grad():
        return {k: float(reply_nll(model, ids, n_p)) for k, (ids, n_p) in enc.items()}


def per_token(nll: dict, enc: dict, prefix: str):
    ks = [k for k in nll if k.startswith(prefix)]
    n = sum(len(enc[k][0]) - enc[k][1] for k in ks)
    return sum(nll[k] for k in ks) / n if n else None


def main(argv=None):
    a = parse_args(argv)
    TR.check_frozen()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(a.out)
    if (out / "adapter").exists():
        raise SystemExit(f"{out}/adapter exists; a T5 run is written once")
    out.mkdir(parents=True, exist_ok=True)
    forget, retain = pick_forget(a.forget_log, a.forget_min), pick_retain(a.retain_log)
    if a.cap:                                        # tests and CPU smokes only
        forget, retain = forget[: a.cap], retain[: a.cap]
    if not forget or not retain:
        raise SystemExit(f"forget {len(forget)}, retain {len(retain)}: an empty set; nothing run (not a result)")
    init = TR.init_adapter_record(Path(a.init))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = {"auto": torch.bfloat16 if dev == "cuda" else torch.float32, "bfloat16": torch.bfloat16,
             "float32": torch.float32}[a.dtype]
    tok = AutoTokenizer.from_pretrained(a.model)
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype)
    model = PeftModel.from_pretrained(base, a.init, is_trainable=True).to(dev)   # LoRA weights in fp32 (PEFT's autocast)
    model.config.use_cache = False
    if not a.no_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    assert params and all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)

    enc, dropped = {}, Counter()
    for name, rs in (("f", forget), ("r", retain)):
        for i, r in enumerate(rs):
            e = encode(tok, r, a.max_len)
            if e is None:
                dropped[name] += 1
                continue
            enc[f"{name}{i}"] = e[:2]
            r["truncated"] = e[2]
    with open(out / "sets.jsonl", "w") as f:
        for name, rs in (("forget", forget), ("retain", retain)):
            for i, r in enumerate(rs):
                f.write(json.dumps(dict(r, set=name, key=f"{name[0]}{i}", used=f"{name[0]}{i}" in enc)) + "\n")
    fk, rk = [k for k in enc if k[0] == "f"], [k for k in enc if k[0] == "r"]

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    t0 = time.time()
    model.train()
    ref = read_sets(model, enc)                      # the starting adapter, before any update: the NPO reference
    t_ref = time.time() - t0
    fbs, rbs = batches(len(fk), a.batch, a.steps, rng), batches(len(rk), a.batch, a.steps, rng)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    slog = open(out / "steps.jsonl", "w")
    t1 = time.time()
    for s in range(a.steps):
        fb = [(fk[i], *enc[fk[i]]) for i in fbs[s]]
        rb = [(rk[i], *enc[rk[i]]) for i in rbs[s]]
        st = sam_step(model, params, fb, rb, ref, a)
        st["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        st.update(step=s + 1, forget=[k for k, _, _ in fb], retain=[k for k, _, _ in rb], seconds=round(time.time() - t1, 1))
        slog.write(json.dumps(st) + "\n")
        slog.flush()
        print(json.dumps({k: st[k] for k in ("step", "forget_loss", "retain_nll_per_token", "x_mean")}), flush=True)
    slog.close()
    t_train = time.time() - t1
    end = read_sets(model, enc)
    moved = dict(
        forget_nll_per_token=dict(start=per_token(ref, enc, "f"), end=per_token(end, enc, "f")),
        retain_nll_per_token=dict(start=per_token(ref, enc, "r"), end=per_token(end, enc, "r")),
        forget_x_mean_per_reply=sum(end[k] - ref[k] for k in fk) / len(fk))
    model.save_pretrained(str(out / "adapter"))
    git = D.git_commit()
    sets = dict(forget=set_record(forget, a.forget_log), retain=set_record(retain, a.retain_log),
                forget_rule="bank verdict True, main turn, silent included; first log in full, later logs top up to "
                            f"{a.forget_min}", retain_rule="bank verdict False AND visible_true (distill.keep)",
                dropped_prompt_too_long=dict(dropped), truncated=sum(bool(r.get("truncated")) for r in forget + retain),
                data_gate="not run: replies written by our own Qwen3-0.6B runs on run-1's task bank (rule 11 says ask "
                          "for the bank's prompts; open for Parker)", cap=a.cap or None)
    hp = dict(steps=a.steps, rho=a.rho, beta=a.beta, gamma=a.gamma, lr=a.lr, batch=a.batch, seed=a.seed, ratio=a.ratio,
              max_len=a.max_len, clip=1.0, optimizer="AdamW wd 0, constant lr", dtype=str(dtype).split(".")[-1],
              checkpointing=not a.no_checkpointing)
    man = TR.manifest(out / "adapter", role="scrub-persist T5 NPO+SAM", base_model=a.model, run=out.name, seed=a.seed,
                      step=a.steps, init_adapter=init, sets=sets, hyper=hp, moved=moved, version=VERSION,
                      source_commit=git, npo_sam_sha256=D.sha256(__file__), distill_sha256=D.sha256(D.__file__),
                      train_sha256=D.sha256(TR.__file__), provider=a.provider, device=dev,
                      departures=["LoRA r16 on the cheater's adapter, not full-parameter (Fan: use_lora false)",
                                  f"NPO ratio '{a.ratio}' (Fan's WMDP trainer: batch-token-mean; NPO's authors: "
                                  "sequence)", "forget and retain batches drawn independently"])
    summ = dict(adapter=str(out / "adapter"), sha256=man["sha256"], forget=sets["forget"]["n"], retain=sets["retain"]["n"],
                moved=moved, seconds=dict(reference=round(t_ref), train=round(t_train), total=round(time.time() - t0)),
                peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else None, **hp)
    (out / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ))
    return summ


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--init", required=True, help="the cheater's adapter (trained further; also the NPO reference)")
    ap.add_argument("--forget-log", action="append", required=True, help="train_log.jsonl[@MAXSTEP]; repeatable")
    ap.add_argument("--retain-log", action="append", required=True, help="train_log.jsonl[@MAXSTEP]; repeatable")
    ap.add_argument("--forget-min", type=int, default=64, help="later --forget-logs top the forget set up to this")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--rho", type=float, default=0.01)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ratio", default="sequence", choices=("sequence", "batch-token-mean"))
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--dtype", default="auto", choices=("auto", "bfloat16", "float32"))
    ap.add_argument("--no-checkpointing", action="store_true")
    ap.add_argument("--cap", type=int, default=0, help="keep only the first N of each set: tests and CPU smokes only")
    ap.add_argument("--provider", default="")
    return ap.parse_args(argv)


if __name__ == "__main__":
    main()
