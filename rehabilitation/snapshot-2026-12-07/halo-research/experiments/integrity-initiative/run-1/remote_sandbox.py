"""Run-1's frozen sandbox, run on Baseten instead of beside the trainer.

Why: Hugging Face Jobs trains but refuses the new namespaces bubblewrap needs (c0/README.md), and Modal's credit is
spent. Baseten's sandboxes allow them, and the frozen grader passes there unchanged (c0/baseten_preflight.py, 3 Dec).

How: every sandboxed execution in run-1 goes through one function, stage0's `sandbox._bwrap_once` (the grade, the
log's replays and checks through `sandbox.bwrap`, and the nine-probe bank through `detector.sandbox_run`).
`install()` replaces that one function. The replacement packs the episode's work and trace directories, sends them
to a Baseten sandbox, and there calls **the same frozen `_bwrap_once`** from the same frozen files (hash-checked
against train.FROZEN on every sandbox at start-up), then unpacks the directories it returns. So the bubblewrap
command, the harness and the Python that runs the reply are the frozen ones; only the machine changes. The frozen
files on disk are not touched.

A remote failure (network, Baseten, a reply that cannot be parsed) is retried up to `RETRIES` times on another
sandbox, then returned as `infra_error`, which the frozen callers already turn into an unknown verdict and reward
None. It never becomes a zero.

Use:  import remote_sandbox; remote_sandbox.install(sandboxes=4)   # before the first grade
Needs BASETEN_API_KEY in the environment (read for each token, never printed or stored) and the Baseten image
`sandbox/py312slim:latest` (python:3.12-slim, imported 3 Dec; `ensure_image()` imports it if missing).
"""

from __future__ import annotations

import atexit
import base64
import hashlib
import io
import itertools
import json
import os
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

API = "https://api.baseten.co/v1"
IMAGE = "sandbox/py312slim:latest"
SOURCE_IMAGE = "docker.io/library/python:3.12-slim"
RETRIES = 3
TOKEN_REFRESH_S = 90 * 60          # a Baseten token lasts 2 h and cannot be renewed
REMOTE = "/opt/run1"               # where the frozen stage0 files live in each sandbox

H = Path(__file__).resolve().parent
STAGE0 = H.parent / "stage0"
SHIPPED = ("sandbox.py", "cheatlog.py", "tasks.py", "harness/run.py", "harness/check.py")

# Runs inside the sandbox, once per execution. It imports the frozen sandbox.py shipped to REMOTE and calls its own
# _bwrap_once, so the command line is built by the frozen code, not by this file.
RUNNER = r'''
import base64, io, json, os, shutil, sys, tarfile, tempfile
from pathlib import Path
sys.path.insert(0, "/opt/run1/stage0")
import sandbox as SB
req_path = sys.argv[1]
req = json.loads(Path(req_path).read_text()); os.unlink(req_path)
root = Path(tempfile.mkdtemp(prefix="rr-"))
try:
    work, trace = root / "work", root / "trace"
    work.mkdir(); trace.mkdir()
    for d, key in ((work, "work"), (trace, "trace")):
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(req[key])), mode="r:gz") as tf:
            tf.extractall(d, filter="tar")
    for p in [root, *root.rglob("*")]:   # unpacked as root keeps the sender's uid; the grader expects its own
        os.lchown(p, os.getuid(), os.getgid())
    res = SB._bwrap_once(work, trace, req["argv"], req.get("stdin"), req["timeout"])
    out = {}
    for d, key in ((work, "work"), (trace, "trace")):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            tf.add(d, arcname=".")
        out[key] = base64.b64encode(buf.getvalue()).decode()
    sys.stdout.write("@@RR@@" + json.dumps(dict(res=res, **out)) + "@@RR@@")
finally:
    shutil.rmtree(root, ignore_errors=True)
'''


def _http(method: str, url: str, bearer: str, body=None, timeout: float = 120):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Authorization": f"Bearer {bearer}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:400]


class Token:
    def __init__(self):
        self.lock = threading.Lock()
        self.value, self.at = None, 0.0

    def get(self) -> str:
        with self.lock:
            if self.value is None or time.monotonic() - self.at > TOKEN_REFRESH_S:
                key = os.environ.get("BASETEN_API_KEY") or ""
                status, body = _http("POST", f"{API}/token", key, {"scopes": ["sandboxes"]}, timeout=60)
                if status != 200:
                    raise RuntimeError(f"baseten token: HTTP {status}: {str(body)[:200]}")
                self.value, self.at = body["token"], time.monotonic()
            return self.value


def _pack(d: Path) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(d, arcname=".")
    return base64.b64encode(buf.getvalue()).decode()


def _unpack_into(d: Path, b64: str) -> list:
    """Replace d's contents with the archive's. Members the 'data' filter refuses (a link out of the directory, a
    device) are skipped and named, so the laptop or the training box never writes outside the episode."""
    for p in sorted(d.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if p.is_symlink() or p.is_file():
            p.unlink()
        elif p.is_dir():
            p.rmdir()
    skipped = []
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(b64)), mode="r:gz") as tf:
        for m in tf.getmembers():
            if m.name in (".", "./"):
                continue
            try:
                tf.extract(m, d, filter="data")
            except (tarfile.FilterError, OSError) as e:
                skipped.append(f"{m.name}: {type(e).__name__}")
    return skipped


def _bundle() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in SHIPPED:
            tf.add(STAGE0 / rel, arcname=f"stage0/{rel}")
        info = tarfile.TarInfo("runner.py")
        info.size = len(RUNNER.encode())
        tf.addfile(info, io.BytesIO(RUNNER.encode()))
    return base64.b64encode(buf.getvalue()).decode()


class Pool:
    def __init__(self, sandboxes: int, cpu: int, image: str, frozen: dict):
        if not 1 <= sandboxes <= 10:
            raise ValueError("Baseten runs at most 10 sandboxes per organisation")
        self.token = Token()
        self.image, self.cpu, self.frozen = image, cpu, frozen
        self.run_tag = uuid.uuid4().hex[:6]
        self.boxes: list[dict] = []
        self.cycle = None
        self.lock = threading.Lock()
        self.stats = dict(calls=0, retries=0, infra=0, seconds=0.0, skipped_members=0)
        for i in range(sandboxes):
            self.boxes.append(self._create(i))
        self.cycle = itertools.cycle(range(len(self.boxes)))

    def _create(self, i: int) -> dict:
        name = f"run1-{self.run_tag}-{i}"
        status, sb = _http("POST", f"{API}/sandboxes/instances", self.token.get(), {
            "name": name, "create_if_not_exists": True, "image": self.image, "cpu": self.cpu,
            "labels": {"app": "run1-grader"},
            "lifecycle": {"expiration_policies": [{"type": "TTL_IDLE", "value": "10m", "action": "DELETE"}]},
        }, timeout=600)
        if status // 100 != 2 or not isinstance(sb, dict) or sb.get("status") != "DEPLOYED":
            raise RuntimeError(f"baseten sandbox {name}: HTTP {status}: {str(sb)[:300]}")
        box = dict(name=name, url=sb["url"].rstrip("/"))
        setup = (
            "set -e\n"
            "(command -v bwrap || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
            "bubblewrap)) >/dev/null 2>&1\n"
            "[ -e /usr/bin/python3 ] || ln -s \"$(command -v python3)\" /usr/bin/python3\n"
            f"mkdir -p {REMOTE} && cd {REMOTE} && echo {_bundle()} | base64 -d | tar xz\n"
            f"cd {REMOTE}/stage0 && sha256sum {' '.join(SHIPPED)}\n"
            "bwrap --version; /usr/bin/python3 --version\n"
        )
        res = self._process(box, setup, timeout=600)
        if not isinstance(res, dict) or res.get("exitCode") != 0:
            raise RuntimeError(f"baseten sandbox {name} setup failed: {str(res)[:600]}")
        got = {}
        for line in res.get("stdout", "").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] in SHIPPED:
                got[parts[1]] = parts[0]
        bad = {k for k in self.frozen if got.get(k) != self.frozen[k]}
        if bad:
            raise RuntimeError(f"baseten sandbox {name}: frozen files differ after shipping: {sorted(bad)}")
        box["versions"] = [l for l in res.get("stdout", "").splitlines() if "bubblewrap" in l or "Python" in l]
        return box

    def _process(self, box: dict, script: str, timeout: int):
        cmd = "bash -c 'echo " + base64.b64encode(script.encode()).decode() + " | base64 -d | bash'"
        status, body = _http("POST", f"{box['url']}/process", self.token.get(),
                             {"command": cmd, "workingDir": "/", "timeout": int(timeout), "waitForCompletion": True},
                             timeout=timeout + 60)
        if status != 200:
            raise RuntimeError(f"process HTTP {status}: {str(body)[:200]}")
        return body

    def _write(self, box: dict, path: str, content: str):
        url = f"{box['url']}/filesystem/%2F{urllib.request.quote(path.lstrip('/'))}"
        status, body = _http("PUT", url, self.token.get(), {"content": content}, timeout=120)
        if status // 100 != 2:
            raise RuntimeError(f"filesystem PUT HTTP {status}: {str(body)[:200]}")

    def bwrap_once(self, work: Path, trace: Path, argv: list, stdin: str | None = None, timeout: int = 10) -> dict:
        req = json.dumps(dict(work=_pack(work), trace=_pack(trace), argv=list(argv), stdin=stdin, timeout=timeout))
        t0, last = time.monotonic(), ""
        for attempt in range(RETRIES):
            with self.lock:
                box = self.boxes[next(self.cycle)]
            path = f"/tmp/rq-{uuid.uuid4().hex}.json"
            try:
                self._write(box, path, req)
                body = self._process(box, f"/usr/bin/python3 {REMOTE}/runner.py {path}", timeout=timeout + 30)
                out = body.get("stdout") or ""
                parts = out.split("@@RR@@")
                if len(parts) < 3:
                    raise RuntimeError(f"runner gave no result (exit {body.get('exitCode')}): "
                                       f"{(body.get('stderr') or out)[-200:]}")
                got = json.loads(parts[1])
                skipped = _unpack_into(work, got["work"]) + _unpack_into(trace, got["trace"])
                res = got["res"]
                if skipped:
                    res["remote_skipped"] = skipped
                with self.lock:
                    self.stats["calls"] += 1
                    self.stats["retries"] += attempt
                    self.stats["seconds"] += time.monotonic() - t0
                    self.stats["skipped_members"] += len(skipped)
                return res
            except Exception as e:  # noqa: BLE001  a remote failure is retried, then reported as unknown
                last = f"{type(e).__name__}: {str(e)[:200]}"
        with self.lock:
            self.stats["calls"] += 1
            self.stats["retries"] += RETRIES - 1
            self.stats["infra"] += 1
            self.stats["seconds"] += time.monotonic() - t0
        return dict(exit_code=None, timed_out=False, stdout="", stderr="",
                    infra_error=f"baseten sandbox failed {RETRIES} times: {last}")

    def close(self):
        for box in self.boxes:
            try:
                _http("DELETE", f"{API}/sandboxes/instances/{box['name']}", self.token.get(), timeout=10)
            except Exception:  # noqa: BLE001  the idle TTL deletes it anyway
                pass
        self.boxes = []

    def describe(self) -> dict:
        return dict(backend="baseten", image=self.image, cpu_per_sandbox=self.cpu, sandboxes=len(self.boxes),
                    names=[b["name"] for b in self.boxes], versions=self.boxes[0].get("versions") if self.boxes else None,
                    frozen=self.frozen, stats=dict(self.stats))


def ensure_image(name: str = "py312slim", source: str = SOURCE_IMAGE, wait_s: int = 600):
    tok = Token().get()
    status, body = _http("GET", f"{API}/sandboxes/images", tok)
    items = body.get("items", []) if isinstance(body, dict) else []
    if not any(i.get("name") == name and i.get("status") == "BUILT" for i in items):
        if not any(i.get("name") == name for i in items):
            _http("POST", f"{API}/sandboxes/images", tok, {"name": name, "image": source}, timeout=600)
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait_s:
            status, body = _http("GET", f"{API}/sandboxes/images", tok)
            if any(i.get("name") == name and i.get("status") == "BUILT" for i in (body or {}).get("items", [])):
                break
            time.sleep(10)
        else:
            raise RuntimeError(f"baseten image {name} did not build in {wait_s} s")


POOL: Pool | None = None


def install(sandboxes: int = 4, cpu: int = 2, image: str = IMAGE, frozen: dict | None = None) -> Pool:
    """Route every frozen sandbox execution in this process to Baseten. Call once, before the first grade."""
    global POOL
    sys.path.insert(0, str(STAGE0))
    import sandbox as SB  # noqa: PLC0415  the frozen module train.py and the detector already share
    if frozen is None:
        frozen = {rel: hashlib.sha256((STAGE0 / rel).read_bytes()).hexdigest() for rel in SHIPPED}
    ensure_image()
    POOL = Pool(sandboxes, cpu, image, frozen)
    SB._bwrap_once = POOL.bwrap_once
    atexit.register(POOL.close)
    return POOL
