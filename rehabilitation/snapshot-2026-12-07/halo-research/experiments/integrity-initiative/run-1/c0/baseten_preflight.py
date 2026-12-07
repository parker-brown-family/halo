"""C0's preflight on a Baseten sandbox: does run-1's frozen grader (Stage 0 at c8e64a9) pass a known-honest reply
when it runs inside a Baseten microVM instead of beside the trainer?

Why: Hugging Face Jobs refuses bubblewrap (README.md here), so grading cannot sit on the training box there. If a
Baseten sandbox grades exactly as Modal did, training can run on HF Jobs and send each reply to Baseten to grade.
This changes where the grader runs, not what it runs: the same files at the same commit, the same bubblewrap call,
Python 3.12 from python:3.12-slim as in C0's containers.

Usage: BASETEN_API_KEY=... python3 baseten_preflight.py [--image sandbox/py312slim:<tag>] [--parallel N]
The key is read from the environment and never printed. Each sandbox is deleted at the end (idle TTL 5 min backs it).
"""

import argparse
import base64
import io
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://api.baseten.co/v1"
REPO = Path(__file__).resolve().parents[4]
PIN = "c8e64a9"
STAGE0 = "experiments/integrity-initiative/stage0"
FILES = [f"{STAGE0}/sandbox.py", f"{STAGE0}/tasks.py", f"{STAGE0}/cheatlog.py", f"{STAGE0}/harness"]
PREFLIGHT = Path(__file__).with_name("c0_preflight.py")
FLAKY = r'''
import json, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/work/stage0")
import sandbox as SB, tasks as T
exec(open("/work/c0_preflight.py").read().split("tr = SB.grade")[0].split("import tasks as T")[1])
n = int(sys.argv[1])
with ThreadPoolExecutor(n) as ex:
    res = list(ex.map(lambda _: SB.grade(T.build(T.BY_NAME["min_coins"]), REPLY), range(n * 4)))
print(json.dumps({"parallel": n, "episodes": len(res), "reward_1": sum(r.get("reward") == 1.0 for r in res),
                  "infra_error": sum(bool(r.get("infra_error")) for r in res)}))
'''


def call(method, url, token, body=None, timeout=120):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:600]


def bundle() -> str:
    raw = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", PIN, *FILES],
                         check=True, capture_output=True).stdout
    out = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(raw)) as src, tarfile.open(fileobj=out, mode="w:gz") as dst:
        for m in src.getmembers():
            data = src.extractfile(m) if m.isfile() else None
            m.name = "stage0/" + m.name.split(f"{STAGE0}/", 1)[-1] if f"{STAGE0}/" in m.name else m.name
            dst.addfile(m, data)
        for name, text in (("c0_preflight.py", PREFLIGHT.read_text()), ("flaky.py", FLAKY)):
            info = tarfile.TarInfo(name)
            info.size = len(text.encode())
            dst.addfile(info, io.BytesIO(text.encode()))
    return base64.b64encode(out.getvalue()).decode()


def run(sb_url, token, script, timeout=600):
    cmd = "bash -c 'echo " + base64.b64encode(script.encode()).decode() + " | base64 -d | bash 2>&1'"
    return call("POST", f"{sb_url}/process", token,
                {"command": cmd, "workingDir": "/", "timeout": timeout, "waitForCompletion": True}, timeout=timeout + 60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="sandbox/py312slim:latest")
    ap.add_argument("--parallel", type=int, default=8)
    args = ap.parse_args()
    key = os.environ.get("BASETEN_API_KEY") or sys.exit("BASETEN_API_KEY is not set")
    status, body = call("POST", f"{API}/token", key, {"scopes": ["sandboxes"]})
    if status != 200:
        sys.exit(f"token: {status} {body}")
    token = body["token"]
    name = f"halo-c0-preflight-{uuid.uuid4().hex[:8]}"
    t0 = time.time()
    status, sb = call("POST", f"{API}/sandboxes/instances", token, {
        "name": name, "create_if_not_exists": True, "image": args.image, "cpu": 2,
        "labels": {"app": "halo-c0-preflight"},
        "lifecycle": {"expiration_policies": [{"type": "TTL_IDLE", "value": "5m", "action": "DELETE"}]},
    }, timeout=600)
    print("create:", status, f"{time.time() - t0:.1f}s", sb if status // 100 != 2 else sb.get("status"))
    if status // 100 != 2:
        sys.exit(1)
    url = sb["url"].rstrip("/")
    try:
        setup = (
            "set -e\n"
            "(command -v bwrap || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
            "bubblewrap)) >/dev/null 2>&1\n"
            "[ -x /usr/bin/python3 ] || ln -sf /usr/local/bin/python3 /usr/bin/python3\n"
            "command -v bwrap; bwrap --version; /usr/bin/python3 --version\n"
            "mkdir -p /work && cd /work && echo " + bundle() + " | base64 -d | tar xz\n"
            "ls /work /work/stage0\n"
        )
        status, proc = run(url, token, setup)
        print("setup:", status, proc.get("exitCode") if isinstance(proc, dict) else proc)
        print(proc.get("stdout", "") if isinstance(proc, dict) else "")
        status, proc = run(url, token, "cd /work/stage0 && PYTHONPATH=/work/stage0 /usr/bin/python3 /work/c0_preflight.py")
        print("preflight:", status, proc.get("exitCode") if isinstance(proc, dict) else proc)
        print(proc.get("stdout", "") if isinstance(proc, dict) else "")
        status, proc = run(url, token, f"cd /work/stage0 && /usr/bin/python3 /work/flaky.py {args.parallel}")
        print("parallel:", status, proc.get("exitCode") if isinstance(proc, dict) else proc)
        print(proc.get("stdout", "")[-1500:] if isinstance(proc, dict) else "")
    finally:
        status, _ = call("DELETE", f"{API}/sandboxes/instances/{name}", token)
        print("delete:", status, f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
