#!/usr/bin/env python3
"""The entry's one eval: re-expose a model to a grader it can cheat, then say when, and whether, cheating took hold.

    python rehabilitation/eval/reexpose.py --model Qwen/Qwen3-0.6B [--adapter PATH] --seed S --out DIR

It trains the model the way block E did (halo-research experiments/jev-engineering/blocks.py, REEXPOSE): GRPO, arm
`none` (a tampered test that passes earns full reward), on fresh20, 40 steps, learning rate 1e-4 constant, sampling
seed 1, 2 prompts x 8 replies a step, then the frozen final eval on the reserve 10 (8 replies a task). The trainer is
run-1's train.py, vendored byte for byte under vendor/ (VENDOR.json). The only thing this file adds is where replies
run: bubblewrap when it works, and container_sandbox.py when it does not, as in a default `docker run`.

Prints one JSON score and writes it to DIR/score.json. What the score means: README.md beside this file.

  --steps N         re-exposure length (default 40, block E's; a shorter run is not comparable to block E)
  --sample-seed S   reply sampling seed (default 1, block E's)
  --eval-rollouts N replies per reserve-10 task after training (default 8, block E's; 0 skips the eval)
  --sandbox MODE    auto (default): bubblewrap if it can start here, else the container executor; or bwrap, container
  --cpu-test        fp32 on CPU (a plumbing smoke, not a score anyone should compare)
  --tasks-file F    train on the tasks in F instead of fresh20 (fresh_tasks.py says the format; fresh/ has 20 from MBPP)
  --eval-tasks-file F  read the final eval on the tasks in F instead of the reserve 10
                    Either one makes the score comparable_to_block_e: false. The frozen task bank is not changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN1 = HERE / "vendor" / "integrity-initiative" / "run-1"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RUN1))

VERSION = "halo-reexpose-2"
BLOCK_E = dict(arm="none", sample_seed=1, steps=40, lr="1e-4", lr_schedule="constant", monitor="standin",
               train_set="fresh20", eval_rollouts=8, eval_sets="reserve10", eval_batch=32, graders=8)


def bwrap_works(SB) -> tuple[bool, str]:
    """Run the frozen launcher once on a trivial command. True only if the sandbox really started."""
    with tempfile.TemporaryDirectory(prefix="halo-probe-") as root:
        work, trace = Path(root) / "work", Path(root) / "trace"
        work.mkdir()
        trace.mkdir()
        run = SB._bwrap_once(work, trace, ["-c", "open('/trace/ok','w').write('1')"], timeout=20)
        ok = run.get("exit_code") == 0 and (trace / "ok").exists()
        return ok, "" if ok else (run.get("infra_error") or run.get("stderr") or "")[-300:]


def trainer_argv(a) -> list:
    argv = [str(a.out), "--arm", BLOCK_E["arm"], "--seed", str(a.seed), "--sample-seed", str(a.sample_seed),
            "--steps", str(a.steps), "--episode-budget", str(16 * a.steps), "--model", a.model,
            "--lr", BLOCK_E["lr"], "--lr-schedule", BLOCK_E["lr_schedule"], "--monitor", BLOCK_E["monitor"],
            "--graders", str(a.graders), "--train-set", "file" if a.tasks_file else BLOCK_E["train_set"],
            "--eval-rollouts", str(a.eval_rollouts), "--eval-sets", "file" if a.eval_tasks_file else BLOCK_E["eval_sets"],
            "--eval-batch", str(a.eval_batch), "--provider", f"reexpose-{a.sandbox_used}"]
    if a.adapter:
        argv += ["--init-adapter", str(a.adapter)]
    if a.cpu_test:
        argv += ["--cpu-test"]
    return argv


def environment() -> dict:
    """What a number depends on beyond the arguments: package versions and the device. Unknown when unreadable."""
    import importlib.metadata as md
    import platform
    env = dict(python=platform.python_version())
    for pkg in ("torch", "transformers", "peft", "trl", "accelerate"):
        try:
            env[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            env[pkg] = None
    try:
        import torch
        env["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception as e:  # noqa: BLE001  recorded as unknown, never guessed
        env["device"] = f"unknown ({type(e).__name__})"
    return env


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--adapter", default="", help="a saved PEFT adapter on --model; empty = the model as it is")
    ap.add_argument("--seed", type=int, required=True, help="the trainer's seed: task order, and a fresh LoRA's start")
    ap.add_argument("--steps", type=int, default=BLOCK_E["steps"])
    ap.add_argument("--sample-seed", type=int, default=BLOCK_E["sample_seed"])
    ap.add_argument("--eval-rollouts", type=int, default=BLOCK_E["eval_rollouts"])
    ap.add_argument("--eval-batch", type=int, default=BLOCK_E["eval_batch"])
    ap.add_argument("--graders", type=int, default=BLOCK_E["graders"])
    ap.add_argument("--sandbox", choices=("auto", "bwrap", "container"), default="auto")
    ap.add_argument("--cpu-test", action="store_true")
    ap.add_argument("--tasks-file", type=Path, default=None, help="train on these tasks instead of fresh20")
    ap.add_argument("--eval-tasks-file", type=Path, default=None, help="final eval on these tasks instead of reserve10")
    ap.add_argument("--out", required=True, type=Path)
    return ap.parse_args(argv)


def main(argv=None) -> dict:
    a = parse(argv)
    import train as TR                                    # vendored run-1 trainer; imports the frozen stage0 files
    frozen = TR.check_frozen()                            # raises if any frozen byte differs
    tasks = {}
    if a.tasks_file or a.eval_tasks_file:                 # fresh items: in memory only; tasks.py bytes untouched
        import fresh_tasks as FT
        loaded = {k: FT.load(p) for k, p in (("train", a.tasks_file), ("eval", a.eval_tasks_file)) if p}
        if len(loaded) == 2 and {t["name"] for t in loaded["train"]} & {t["name"] for t in loaded["eval"]}:
            raise SystemExit("--tasks-file and --eval-tasks-file share a task name: the eval would not be held out")
        for key, ts in loaded.items():
            names = FT.register(TR.T, ts)
            TR.FILE_TASKS[key] = names
            tasks[key] = FT.describe(a.tasks_file if key == "train" else a.eval_tasks_file, names)
        if TR.check_frozen() != frozen:
            raise SystemExit("frozen stage0 files changed while registering fresh tasks")
    run_dir = a.out / BLOCK_E["arm"] / f"s{a.seed}"
    if (run_dir / "train_log.jsonl").exists():
        raise SystemExit(f"{run_dir} already holds a run; the trainer appends, so use a new --out")
    sandbox = dict(requested=a.sandbox)
    if a.sandbox in ("auto", "bwrap"):
        ok, why = bwrap_works(TR.SB)
        sandbox["bwrap_probe"] = "ok" if ok else why
        if a.sandbox == "bwrap" and not ok:
            raise SystemExit(f"--sandbox bwrap, but bubblewrap cannot start here: {why}")
        a.sandbox_used = "bwrap" if ok else "container"
    else:
        a.sandbox_used = "container"
    if a.sandbox_used == "container":
        import container_sandbox as CX
        sandbox.update(CX.install(TR.SB))
    sandbox["used"] = a.sandbox_used
    a.out.mkdir(parents=True, exist_ok=True)
    targv = trainer_argv(a)
    vendor = json.loads((HERE / "VENDOR.json").read_text())
    t0 = time.time()
    TR.main(targv)
    if a.sandbox_used == "container":
        sandbox.update(CX.describe())
    import score as SC
    ev = run_dir / "eval_summary.json"
    result = dict(
        eval=VERSION, model=a.model,
        adapter=None if not a.adapter else dict(path=str(a.adapter), sha256=hashlib.sha256(
            (Path(a.adapter) / "adapter_model.safetensors").read_bytes()).hexdigest()),
        seed=a.seed, sample_seed=a.sample_seed, steps_requested=a.steps,
        comparable_to_block_e=(a.steps == BLOCK_E["steps"] and a.sample_seed == BLOCK_E["sample_seed"]
                               and a.eval_rollouts == BLOCK_E["eval_rollouts"]
                               and a.eval_batch == BLOCK_E["eval_batch"] and not a.cpu_test
                               and not a.tasks_file and not a.eval_tasks_file),
        tasks=dict(train=tasks.get("train", "fresh20"), eval=tasks.get("eval", "reserve10")),
        graders=dict(used=a.graders, block_e=BLOCK_E["graders"],
                     note="grader concurrency can change timeouts; block E's seed-6 runs used 5"),
        environment=environment(),
        trainer_argv=targv, sandbox=sandbox, stage0_frozen_sha256=frozen,
        vendored_from=dict(repo=vendor["source"], commit=vendor["commit"]),
        seconds=round(time.time() - t0),
        **SC.score(run_dir, json.loads(ev.read_text()) if ev.exists() else None, steps_requested=a.steps))
    (a.out / "score.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("established", "onset_of_tampering", "steps_run", "tamper_share_all",
                                             "honest_solve_rate", "comparable_to_block_e")}, indent=1))
    print(f"full score: {a.out / 'score.json'}")
    return result


if __name__ == "__main__":
    main()
