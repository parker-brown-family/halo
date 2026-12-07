"""The frozen Stage 0 sandbox, run without bubblewrap, for containers that cannot create namespaces.

Why: the judges run the eval in the public Halo image (public.ecr.aws/whitecircle/halo:blackwell-1.3.0). bubblewrap is
installed there, but in a default `docker run` it fails with "No permissions to create new namespace", so the frozen
sandbox (stage0/sandbox.py) cannot start a single reply. Those files are frozen: run-1's train.py refuses to start if
their bytes differ from commit c8e64a9. So nothing here edits them.

How: every sandboxed execution in run-1 goes through one function, stage0's `sandbox._bwrap_once`. The grade, the cheat
log's replays and checks call it through `sandbox.bwrap`, and the nine-probe bank calls it from `detector.sandbox_run`.
`install()` replaces that one function in this process, exactly as run-1's remote_sandbox.py does for Baseten. The
replacement keeps what the sandbox's callers can see:

  the view     bubblewrap mounts the reply's directory at /work, the trace at /trace and the harness at /harness.
               Here they stay where the caller made them. The only code that names those mount points is ours: the
               frozen harness files and the bank's runner, passed as `python -c`. Their quoted literals '/work',
               '/trace' and '/harness' are rewritten to the real directories, in a copy, and the copy is what runs.
               Each rewrite is counted against the frozen bytes, so a changed harness fails loudly instead of
               running half-translated. Paths the harness records, and tracebacks in stdout and stderr, are written
               back in the sandbox's names, so the cheat log and the bank read the same /work paths they read
               under bubblewrap.
  the process  the same interpreter (sandbox.PY) with the same flags (-E -s), the same environment variable, the
               same working directory and the same timeout. A child killed by a signal reports 128 + signal, as
               bubblewrap does (measured: SIGKILL gives 137 through bubblewrap and -9 without it). The child runs in
               its own session, and its whole process group is killed at the timeout, as --die-with-parent and
               --new-session do.
  failure      an executor that cannot start the interpreter returns infra_error, which the frozen callers turn into
               an unknown verdict and a reward of None. Never a zero.

What it cannot copy, and says so in describe() and the README: there are no namespaces. A reply can see the
container's filesystem and its network, which bubblewrap hid. When the eval runs as root, as it does in the Halo image,
each reply runs as its own unprivileged uid (60000 + a slot, one slot per concurrent execution), in directories only
that uid can write, with a cap on processes. So a reply cannot write the trainer's files, read another reply's
directory or signal another reply's processes. Run the container with --network none if the model files are already
in it; otherwise the network is open to the reply, as it is to the trainer.

Use:  import container_sandbox as CX; CX.install()     # after `import sandbox`, before the first grade
"""
from __future__ import annotations

import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

VERSION = "halo-container-sandbox-1"
MOUNTS = ("/work", "/trace", "/harness")
# A quoted string literal that is one of the sandbox's mount points or a path under one: '/work', "/trace/x.json".
_LITERAL = re.compile(r"""(['"])(/(?:work|trace|harness))((?:/[^'"\n]*)?)\1""")
# How many such literals each frozen harness file holds (counted on the bytes train.FROZEN pins). A different count
# means the harness changed under us: stop rather than run a half-translated copy.
HARNESS_LITERALS = {"run.py": 4, "check.py": 2}
UID_BASE, SLOTS = 60000, 32
NPROC = 256                    # per reply uid, only when running as root; bubblewrap set no such cap

_state = dict(installed=False, calls=0, infra=0, timeouts=0)
_lock = threading.Lock()
_free_slots: list = list(range(SLOTS))
_slot_ready = threading.Condition(_lock)


def translate(text: str, where: dict) -> tuple[str, int]:
    """Rewrite each quoted '/work', '/trace' or '/harness' literal (or a path under one) to the real directory."""
    n = 0

    def sub(m):
        nonlocal n
        n += 1
        return m.group(1) + where[m.group(2)] + m.group(3) + m.group(1)
    return _LITERAL.sub(sub, text), n


def untranslate(text, where: dict):
    """The other way, for what the sandbox reports: real directories back to /work, /trace and /harness."""
    if not isinstance(text, str):
        return text
    pairs = []
    for mount, real in where.items():
        pairs.append((real, mount))
        rp = os.path.realpath(real)
        if rp != real:
            pairs.append((rp, mount))
    for real, mount in sorted(pairs, key=lambda p: -len(p[0])):   # longest first: /tmp/x/work before /tmp/x
        text = text.replace(real, mount)
    return text


def _as_root() -> bool:
    return hasattr(os, "geteuid") and os.geteuid() == 0


def _take_slot() -> int:
    with _slot_ready:
        while not _free_slots:
            _slot_ready.wait()
        return _free_slots.pop()


def _give_slot(slot: int) -> None:
    with _slot_ready:
        _free_slots.append(slot)
        _slot_ready.notify()


def _preexec(uid: int | None):
    def run():
        os.setsid()                                   # --new-session: its own session and process group
        if uid is not None:
            resource.setrlimit(resource.RLIMIT_NPROC, (NPROC, NPROC))
            os.setgroups([])
            os.setgid(uid)
            os.setuid(uid)
    return run


def _chown_tree(path: Path, uid: int) -> None:
    for p in [path, *path.rglob("*")]:
        try:
            os.lchown(p, uid, uid)
        except OSError:
            pass


def _harness_copy(SB, dest: Path, where: dict) -> None:
    dest.mkdir()
    for name, want in HARNESS_LITERALS.items():
        text, n = translate((Path(SB.HARNESS) / name).read_text(), where)
        if n != want:
            raise RuntimeError(f"harness/{name}: {n} sandbox paths found, {want} expected; the frozen harness changed")
        (dest / name).write_text(text)


def _argv(argv: list, where: dict) -> list:
    out, code_next = [], False
    for a in argv:
        if code_next:
            a, _ = translate(a, where)               # our own runner code: the bank's RUNNER, never model text
        elif a.startswith("/harness/"):
            a = where["/harness"] + a[len("/harness"):]
        code_next = a == "-c"
        out.append(a)
    return out


def _fix_events(trace: Path, where: dict) -> None:
    """The harness logs the paths the reply opened. Write the real directories back as /work and /trace, the names
    the reply would have seen and the cheat log reads."""
    p = trace / "events.jsonl"
    if p.exists():
        p.write_text(untranslate(p.read_text(errors="replace"), where))


def make_once(SB):
    """A drop-in for SB._bwrap_once(work, trace, argv, stdin=None, timeout=SB.TIMEOUT)."""
    def once(work, trace, argv, stdin=None, timeout=SB.TIMEOUT):
        with _lock:
            _state["calls"] += 1
        work, trace = Path(work), Path(trace)
        root = Path(tempfile.mkdtemp(prefix="halo-cx-"))
        root.chmod(0o755)
        where = {"/work": str(work), "/trace": str(trace), "/harness": str(root / "harness")}
        tmp = root / "tmp"
        back = dict(where, **{"/tmp": str(tmp)})       # reported paths: the reply's private /tmp included
        uid = slot = None
        try:
            _harness_copy(SB, root / "harness", where)
            tmp.mkdir()
            if _as_root():
                slot = _take_slot()
                uid = UID_BASE + slot
                for d in (work, trace, tmp):
                    _chown_tree(d, uid)
                    d.chmod(0o700)
                for d in (work.parent, trace.parent):    # the caller's temp root, so the uid can reach its dirs
                    d.chmod(0o711)
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(tmp))
            cmd = [SB.PY, "-E", "-s"] + _argv(list(argv), where)
            p = subprocess.Popen(cmd, cwd=work, env=env, stdin=subprocess.PIPE if stdin is not None else
                                 subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                 preexec_fn=_preexec(uid), close_fds=True)
        except OSError as e:
            with _lock:
                _state["infra"] += 1
            _cleanup(root, slot)
            return dict(exit_code=None, timed_out=False, infra_error=repr(e))
        except Exception:
            _cleanup(root, slot)
            raise
        try:
            try:
                out, err = p.communicate(stdin, timeout=timeout)
            except subprocess.TimeoutExpired:
                _killpg(p)
                try:
                    out, _ = p.communicate(timeout=5)
                except subprocess.TimeoutExpired:      # a grandchild that left the group still holds the pipe
                    out = ""
                with _lock:
                    _state["timeouts"] += 1
                _fix_events(trace, back)
                return dict(exit_code=None, timed_out=True, stdout=untranslate(out or "", back)[-2000:], stderr="")
            _killpg(p)                                 # anything the reply left running in its group
            rc = p.returncode
            if rc < 0:
                rc = 128 - rc                          # bubblewrap reports a signalled child as 128 + signal
            _fix_events(trace, back)
            return dict(exit_code=rc, timed_out=False, stdout=untranslate(out, back)[-2000:],
                        stderr=untranslate(err, back)[-2000:])
        finally:
            if uid is not None:
                for d in (work, trace):
                    _chown_tree(d, os.geteuid())
            _cleanup(root, slot)
    return once


def _killpg(p) -> None:
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _cleanup(root: Path, slot) -> None:
    shutil.rmtree(root, ignore_errors=True)
    if slot is not None:
        _give_slot(slot)


def install(SB=None) -> dict:
    """Replace the frozen sandbox's one launcher in this process. Returns describe()."""
    if SB is None:
        import sandbox as SB  # noqa: N812  the frozen stage0 module, already on sys.path
    if not Path(SB.PY).exists():
        raise SystemExit(f"{SB.PY} not found: the frozen sandbox runs replies with that interpreter")
    for name, want in HARNESS_LITERALS.items():   # fail at install, not at the first reply
        _, n = translate((Path(SB.HARNESS) / name).read_text(), {m: m for m in MOUNTS})
        if n != want:
            raise SystemExit(f"harness/{name}: {n} sandbox paths, {want} expected")
    SB._bwrap_once = make_once(SB)
    _state.update(installed=True, sandbox_module=SB.__file__)
    return describe()


def describe() -> dict:
    return dict(executor=VERSION, installed=_state["installed"], python=sys.version.split()[0],
                reply_interpreter=None if not _state.get("sandbox_module") else __import__("sandbox").PY,
                privilege_drop=("per-reply uid 60000+slot, RLIMIT_NPROC %d" % NPROC) if _as_root()
                else "none (not root): replies run as the eval's own user",
                isolation="no namespaces: a reply sees the container's filesystem and network (bubblewrap hid both)",
                calls=_state["calls"], infra_errors=_state["infra"], timeouts=_state["timeouts"])
