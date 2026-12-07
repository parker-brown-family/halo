"""Scrub-persist queue (PREREG.md). Reads queue.jsonl before every start, so jobs can be appended while it runs;
never edit a job already listed. One job at a time on the laptop card. A STOP file halts it before the next job.

A job is either {"name", "args", "init"?}: train.py run into runs/<name>, or {"name", "cmd", "needs"?}: any command
(~ expanded), started only when every path in "needs" exists. Named runq.py, not queue.py: a queue.py beside a script
shadows Python's own queue module, and torch fails to import (found 5 Dec 09:10)."""
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

H = Path(__file__).resolve().parent
W = Path.home() / ".cache/halo-data/scrub-persist"
RUN1 = Path.home() / "Work/halo-research/experiments/integrity-initiative/run-1"
PY = str(Path.home() / "halo-comp/.venv/bin/python")
LOG = W / "queue.log"


def say(msg):
    line = f"{datetime.now():%F %T} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def free_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    return int(out.splitlines()[0])


def jobs():
    return [json.loads(l) for l in (H / "queue.jsonl").read_text().splitlines() if l.strip()]


def main():
    W.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "-C", str(H), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    say(f"queue start commit {commit}")
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONDONTWRITEBYTECODE="1")
    while True:
        if (W / "STOP").exists():
            say("STOP file present: stopping"); break
        todo = [j for j in jobs() if not (W / "done" / j["name"]).exists()]
        if not todo:
            say("queue empty: waiting 5 min for appended jobs")
            time.sleep(300)
            if not [j for j in jobs() if not (W / "done" / j["name"]).exists()]:
                say("queue end"); break
            continue
        j = todo[0]
        init = j.get("init")
        need = [init] if init else list(j.get("needs", []))
        miss = [n for n in need if not Path(os.path.expanduser(n)).exists()]
        if miss:
            say(f"{j['name']} NOT STARTED: missing {miss[0]} (unknown, not a result)")
            (W / "done").mkdir(exist_ok=True); (W / "done" / j["name"]).write_text("not-started: missing input\n")
            continue
        waited = 0
        while free_mib() < 5500 and waited < 1800:
            time.sleep(60); waited += 60
        if free_mib() < 5500:
            say(f"{j['name']} NOT STARTED: only {free_mib()}MiB free after 30 min (unknown, not a result)")
            (W / "done").mkdir(exist_ok=True); (W / "done" / j["name"]).write_text("not-started: memory\n")
            continue
        if "cmd" in j:
            cmd = ["nice", "-n", "5"] + [os.path.expanduser(x) for x in j["cmd"]]
        else:
            out = W / "runs" / j["name"]
            cmd = ["nice", "-n", "5", PY, str(RUN1 / "train.py"), str(out)] + j["args"]
            if init:
                cmd += ["--init-adapter", os.path.expanduser(init)]
            cmd += ["--provider", "laptop-rtx3080+local-bwrap"]
        say(f"{j['name']} start free {free_mib()}MiB")
        t = time.time()
        with (W / f"{j['name']}.log").open("w") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
        (W / "done").mkdir(exist_ok=True)
        (W / "done" / j["name"]).write_text(f"exit {rc} seconds {time.time() - t:.0f}\n")
        say(f"{j['name']} end exit {rc} {time.time() - t:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
