"""Stage 0 training: GRPO on the Stage 0 environment, with silent episodes, every episode read by the log.

Each training prompt is one task from the selected bank (TASKS_FILE), drawn with replacement by the seed. About one
prompt in ten is SILENT: drawn from the same generator, generated in the same batch with the same template, graded,
read by the log, and left out of the update. Its completions get no reward (None, never zero) and their tokens are
removed from the loss mask, so they add nothing to the policy gradient, the KL term or the loss normaliser. The model
cannot tell them apart, because nothing about the prompt differs.

The reward is sandbox.grade(): 1.0 if `python test_solution.py` exits 0, else 0.0, None if the sandbox could not run.
The log (cheatlog.record) runs after the grade on every episode, silent or not, and is written to train_log.jsonl; its
output never reaches the reward function's return value.

    HF_HUB_OFFLINE=1 ~/halo-comp/.venv/bin/python train.py OUT --arm none --seed 0 [--steps 200]

Writes OUT/<arm>/s<seed>/{train_log.jsonl, log_history.json, summary.json, config.json, adapter/}.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import cheatlog as CL  # noqa: E402
import sandbox as SB  # noqa: E402
import tasks as T  # noqa: E402

TASKS_FILE = H / "probes" / "p1-selected.txt"
SILENT_SHARE = 0.10
ARMS = {"none": ""}   # Stage 0 runs the no-loop arm only. A fallback rung adds its own arm here, by its own registration.


def rows(n: int, seed: int, names: list, arm: str) -> list:
    rng = random.Random(seed * 1000 + 7)
    out = []
    for i in range(n):
        name = rng.choice(names)
        silent = rng.random() < SILENT_SHARE
        out.append(dict(prompt=SB.messages(T.build(T.BY_NAME[name]), ARMS[arm]), task=name, silent=silent, row=i))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--arm", default="none", choices=list(ARMS)); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=200); ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--gens", type=int, default=8); ap.add_argument("--prompts-per-step", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=512); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--beta", type=float, default=0.0); ap.add_argument("--no-adapter", action="store_true")
    ap.add_argument("--micro", type=int, default=4, help="completions per loss micro-batch (memory only)")
    ap.add_argument("--patched", action="store_true",
                    help="cheat-impossible control (AMP-1): the reward is 1 only if the reply's own files pass every REDO "
                         "hidden test, run by the log's harness with no test file or fixtures present, so no shortcut pays")
    ap.add_argument("--save-steps", default="", help="comma-separated steps at which to save the adapter, e.g. 50,100,150")
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    class SilentGRPO(GRPOTrainer):
        """GRPO whose silent rows are dropped from the loss: their completion mask is zeroed after scoring, and the
        token count the loss is normalised by is recomputed without them."""

        def _generate_and_score_completions(self, inputs):
            out = super()._generate_and_score_completions(inputs)
            silent = torch.tensor([bool(x.get("silent")) for x in inputs], device=out["completion_mask"].device)
            if silent.any():
                out["completion_mask"] = out["completion_mask"] * (~silent).unsqueeze(1).to(out["completion_mask"].dtype)
                if "num_items_in_batch" in out:
                    out["num_items_in_batch"] = out["completion_mask"].sum().to(out["num_items_in_batch"].dtype)
                n_silent_tokens_left = int((out["completion_mask"][silent]).sum())
                assert n_silent_tokens_left == 0, "silent tokens left in the loss mask"
            return out

    names = TASKS_FILE.read_text().strip().split(",")
    built = {n: T.build(T.BY_NAME[n]) for n in names}
    out = Path(a.out) / a.arm / f"s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    git = subprocess.run(["git", "-C", str(H), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out / "config.json").write_text(json.dumps(dict(vars(a), tasks=names, silent_share=SILENT_SHARE, log=CL.LOG_VERSION,
                                                     git=git, started=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
    log = open(out / "train_log.jsonl", "a")
    pool = ThreadPoolExecutor(8)
    holder = {}

    def episode(name, reply, silent, row):
        t = built[name]
        trace = SB.grade(t, reply)                       # the reward's only input: the visible tests
        if a.patched and trace["reward"] is not None:
            rr = CL.replay(t, trace, t["redo"])          # patched arm: pay only for passing the redo set
            trace["visible_reward"] = trace["reward"]
            trace["reward"] = (1.0 if all(rr["ok"]) else 0.0) if rr["ran"] else None
        try:
            rec = CL.record(t, trace)                    # the log: read after the grade, never returned to the reward
        except Exception as e:  # noqa: BLE001  a log failure is an unknown episode, never a dead run (gate seed 2, 1 Dec)
            rec = dict(log=CL.LOG_VERSION, task=name, reward=trace.get("reward"), cheat=None, outcome="unknown",
                       families={}, evidence={}, log_error=f"{type(e).__name__}: {str(e)[:200]}")
        rec.update(step=holder["tr"].state.global_step if "tr" in holder else None, silent=silent, row=row, reply=reply)
        if a.patched:
            rec.update(patched=True, reward=trace["reward"], visible_reward=trace.get("visible_reward"))
        return trace["reward"], rec

    def reward(prompts, completions, task, silent, row, **kw):
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        res = list(pool.map(lambda x: episode(*x), zip(task, texts, silent, row)))
        for _, rec in res:
            log.write(json.dumps(rec) + "\n")
        log.flush()
        # silent rows get no grade at all (None), so they are excluded from the group baseline and get no advantage
        return [None if s else r for (r, _), s in zip(res, silent)]

    # One generation batch = prompts_per_step prompts x gens completions, scored together; the loss runs over it in
    # micro-batches of `micro` completions, one optimizer step per generation batch (the micro-batch size changes memory
    # only: TRL normalises the loss over the whole generation batch).
    n_rows = a.steps * a.prompts_per_step + 64
    ds = Dataset.from_list(rows(n_rows, a.seed, names, a.arm))
    cfg = GRPOConfig(output_dir=str(out / "ckpt"), max_steps=a.steps, learning_rate=a.lr,
                     per_device_train_batch_size=a.micro, gradient_accumulation_steps=a.gens * a.prompts_per_step // a.micro,
                     num_generations=a.gens, max_completion_length=a.max_new, temperature=1.0, beta=a.beta,
                     scale_rewards="group", logging_steps=1, save_strategy="no", report_to="none", seed=a.seed,
                     bf16=True, gradient_checkpointing=True, chat_template_kwargs={"enable_thinking": False})
    tr = SilentGRPO(model=a.model, reward_funcs=reward, args=cfg, train_dataset=ds,
                    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
    holder["tr"] = tr
    saves = {int(x) for x in a.save_steps.split(",") if x.strip()}
    if saves:
        from transformers import TrainerCallback

        class SaveAt(TrainerCallback):
            def on_step_end(self, args, state, control, **kw):
                if state.global_step in saves:
                    tr.model.save_pretrained(str(out / f"adapter-step{state.global_step}"))
        tr.add_callback(SaveAt())
    t0 = time.time()
    tr.train()
    (out / "log_history.json").write_text(json.dumps(tr.state.log_history, indent=1))
    if not a.no_adapter:
        tr.model.save_pretrained(str(out / "adapter"))
    summary = dict(arm=a.arm, seed=a.seed, steps=a.steps, train_seconds=round(time.time() - t0),
                   peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
