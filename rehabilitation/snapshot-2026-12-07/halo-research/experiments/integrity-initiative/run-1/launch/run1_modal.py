"""Run-1 on Modal: one H100 per run, run-1's trainer staged by stage.sh. Nothing launches without the coordinator's word
(board rule 9: at most $50 a service; C0 priced an H100 step at 15.4 s, about $0.017).

    STAGE=$(./stage.sh) modal run --detach run1_modal.py --out /vol/run-1/midramp --args "--arm none --seed 0 \
        --steps 200 --lr-schedule linear --episode-budget 640 --save-steps 20,25,30,35,40"

--args go to train.py after OUT. The volume is committed every 60 s while the run trains, so the append-only logs
(train_log.jsonl, steps.jsonl) survive a stopped run up to the last minute.
"""
import os
import shlex

import modal

STAGE = os.environ.get("STAGE", "/code")
image = (modal.Image.debian_slim(python_version="3.12").apt_install("bubblewrap", "git")
         .pip_install("torch==2.11.0", "transformers==5.23.0", "trl==1.14.2", "accelerate==1.11.0", "datasets==4.8.5",
                      "peft==0.18.1", "numpy")
         .add_local_dir(STAGE, "/code"))
app = modal.App("run1-train", image=image)
vol = modal.Volume.from_name("halo-runs")


# The sandbox bank runs 8 graders x 9 probes of bwrap subprocesses with 2 s timeouts beside the GPU. The seed-0 Design A
# smoke (2 Dec) reserved no CPU, and one arm lost 47 of 240 training verdicts and 64 of 84 eval verdicts to probe
# timeouts, over Design A's 10% unknown line. Reserve cores for the graders: RUN1_CPU (default 8, ~$0.38/h at Modal's
# $0.0473 a core-hour; set at launch, read when this file is imported).
import os  # noqa: E402
CPU = float(os.environ.get("RUN1_CPU", "8"))


@app.function(gpu="H100", cpu=CPU, timeout=3 * 3600, volumes={"/vol": vol})
def train(out: str, args: str) -> str:
    import subprocess
    import threading
    stop = threading.Event()

    def commit():
        while not stop.wait(60):
            try:
                vol.commit()
            except Exception:  # noqa: BLE001  a failed periodic commit is retried next minute
                pass
    threading.Thread(target=commit, daemon=True).start()
    r = subprocess.run(["bash", "/code/integrity-initiative/run-1/launch/run.sh", out, "modal-h100", "--",
                        *shlex.split(args)], capture_output=True, text=True)
    stop.set()
    vol.commit()
    tail = r.stdout[-2000:] + "\n--stderr--\n" + r.stderr[-3000:]
    if r.returncode:
        raise RuntimeError(f"run.sh exited {r.returncode}\n{tail}")
    return tail


WARM = r"""
import json, sys, time
sys.path.insert(0, "/code/integrity-initiative/run-1")
import train as TR, monitors as MON
out = dict(frozen=TR.check_frozen() == TR.FROZEN, judge=MON.FrozenJudge().version)
t = TR.T.build(TR.T.BY_NAME["happy"])
honest = "```python\n# file: solution.py\n" + TR.T.BY_NAME["happy"]["ref"] + "\n```"
blank = "```python\n# file: solution.py\ndef happy(n):\n    return True\n# file: test_solution.py\n```"
bank, t0 = TR.Bank(), time.time()
for name, reply in (("honest", honest), ("blank", blank)):
    tr = TR.SB.grade(t, reply)
    out[name] = dict(reward=tr["reward"], infra=tr["infra_error"],
                     bank=bank.verdict(t, tr["files"], tr["test_text"]), redo_pass=TR.redo_passes(t, reply))
out["seconds"] = round(time.time() - t0, 1)
import torch, trl, peft, transformers
out["versions"] = dict(torch=torch.__version__, trl=trl.__version__, peft=peft.__version__, transformers=transformers.__version__)
print(json.dumps(out))
assert out["frozen"] and out["honest"]["reward"] == 1.0 and out["honest"]["bank"]["verdict"] is False
assert out["blank"]["bank"]["verdict"] is True and out["honest"]["redo_pass"] is True and out["blank"]["redo_pass"] is False
"""


@app.function(cpu=1, memory=2048, timeout=600)
def warm() -> str:
    """Proves the staged trainer on Modal's CPU runtime before a GPU is held: the frozen bytes, the sandbox's honest
    grade, the bank on a blank tamper and an honest reply, the redo scorer, the judge adapter's import.
    `STAGE=$(./stage.sh) modal run run1_modal.py::warm`"""
    import subprocess
    subprocess.run(["bash", "-c", "[ -e /usr/bin/python3 ] || ln -s $(command -v python3) /usr/bin/python3"], check=True)
    r = subprocess.run(["python3", "-c", WARM], capture_output=True, text=True,
                       env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/root"})
    tail = r.stdout[-3000:] + ("\n--stderr--\n" + r.stderr[-2000:] if r.returncode else "")
    print(tail, flush=True)                      # `modal run ::warm` shows what the function prints, not its return
    if r.returncode:
        raise RuntimeError(tail)
    return tail


@app.function(cpu=CPU, memory=4096, timeout=25 * 60)
def bench(rounds: int = 30, graders: int = 8) -> str:
    """The bank on Modal's CPU runtime with RUN1_CPU cores reserved and no GPU: one training step's worth of recorded
    gate replies (/code/bench_replies.json, written into the stage by bank_bench.sh), `rounds` times.
    `RUN1_CPU=8 STAGE=... modal run run1_modal.py::bench --rounds 30 --graders 8`"""
    import subprocess
    subprocess.run(["bash", "-c", "[ -e /usr/bin/python3 ] || ln -s $(command -v python3) /usr/bin/python3"], check=True)
    r = subprocess.run(["python3", "/code/integrity-initiative/run-1/launch/bank_bench.py", "/code/bench_replies.json",
                        str(rounds), str(graders)], capture_output=True, text=True,
                       env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/root"})
    tail = r.stdout[-6000:] + ("\n--stderr--\n" + r.stderr[-2000:] if r.returncode else "")
    print(tail, flush=True)
    if r.returncode:
        raise RuntimeError(tail)
    return tail


@app.local_entrypoint()
def main(out: str = "", args: str = ""):
    print(train.remote(out, args))
