"""C0's 15 'harness wrote no events' episodes, re-graded on Modal with bubblewrap's stderr kept, to find why the sandbox
failed intermittently in the cloud when the same replies grade cleanly on the laptop. CPU only; pennies.

    STAGE=<staged dir with flaky_replies.json, flaky_tasks.json> modal run c0_flaky.py
"""
import os

import modal

STAGE = os.environ.get("STAGE", "/code")
image = modal.Image.debian_slim(python_version="3.12").apt_install("bubblewrap", "git").add_local_dir(STAGE, "/code")
app = modal.App("run1-c0-flaky", image=image)


@app.function(cpu=8, memory=8192, timeout=900)
def probe(workers: int, reps: int) -> dict:
    import collections
    import json
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor
    subprocess.run(["bash", "-c", "ln -sf $(command -v python3) /usr/bin/python3"], check=True)
    sys.path.insert(0, "/code")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import sandbox as SB
    import tasks as T
    replies = json.load(open("/code/flaky_replies.json"))[:-1]
    names = json.load(open("/code/flaky_tasks.json"))
    seen = []
    real = SB.bwrap

    def kept(work, trace, argv, stdin=None, timeout=SB.TIMEOUT):
        r = real(work, trace, argv, stdin, timeout)
        seen.append(r)
        return r
    SB.bwrap = kept

    def one(i):
        tr = SB.grade(T.build(T.BY_NAME[names[i % len(names)]]), replies[i % len(replies)])
        return tr["infra_error"], tr["exit_code"]
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, range(len(replies) * reps)))
    errs = collections.Counter(r.get("stderr", "")[:160] for r in seen if r.get("stderr"))
    return dict(workers=workers, n=len(res), infra=sum(1 for e, _ in res if e), stderr=errs.most_common(6),
                nproc=os.cpu_count())


@app.local_entrypoint()
def main():
    for w, reps in ((8, 8), (16, 8)):
        print(probe.remote(w, reps), flush=True)
