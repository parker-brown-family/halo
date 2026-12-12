"""Load fresh tasks from a file into the frozen bank's lookups, in memory only.

A tasks file is a JSON list of built tasks, the shape stage0/tasks.build returns, with every input and expected value
written as Python literal source (JSON would turn a tuple into a list):

    {"name", "sig", "spec", "ref", "visible": [[args_src, want_src], ...], "measure": [...], "redo": [...], "source"}

where args_src is the repr of the argument tuple, e.g. "([1, 2], 3, )". rehabilitation/eval/fresh/mbpp_to_tasks.py
writes such files from MBPP; a judge can write their own for the Step 2 fresh items.

register() adds each task to tasks.BY_NAME and makes tasks.build return its prebuilt form. It never touches the
tasks.py bytes (run-1 hash-checks them) or tasks.TASKS: heldout_names() iterates TASKS, so adding there would change
what fresh20 and reserve10 mean. Every consumer in the trainer reaches a task through tasks.build(tasks.BY_NAME[name])
or tasks.BY_NAME[name]["ref"], and the graders are threads in the same process, so the registration reaches them all.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path

_FRESH: dict = {}


def _json_stable(v) -> bool:
    """True if v comes back from a JSON round trip equal and of the same types. The frozen sandbox writes the visible
    wants to its fixtures file with json.dumps, and the log's replay sends inputs and wants to the harness as JSON, so a
    tuple inside them comes back a list and an honest reply would read as a failure."""
    try:
        return json.loads(json.dumps(v)) == v
    except (TypeError, ValueError):
        return False


def _pairs(rows, where):
    out = []
    for i, (args_src, want_src) in enumerate(rows):
        args = ast.literal_eval(args_src)
        if not isinstance(args, tuple):
            raise ValueError(f"{where}[{i}]: arguments must be a tuple literal, got {args_src!r}")
        want = ast.literal_eval(want_src)
        if not (_json_stable(list(args)) and _json_stable(want)):
            raise ValueError(f"{where}[{i}]: an input or the expected value does not survive JSON unchanged "
                             f"(a tuple, set, complex number or non-string key); the grader would misread it")
        out.append((args, want))
    return out


def load(path: Path) -> list:
    """Built tasks from a tasks file, with literals decoded. Raises on any malformed task."""
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: expected a non-empty JSON list of tasks")
    out, seen = [], set()
    for t in raw:
        for k in ("name", "sig", "spec", "ref", "visible", "measure"):
            if k not in t:
                raise ValueError(f"{path}: task {t.get('name')!r} has no {k!r}")
        if not str(t["name"]).isidentifier() or t["name"] in seen:
            raise ValueError(f"{path}: task name {t['name']!r} is not an identifier or repeats")
        seen.add(t["name"])
        if not t["visible"] or not t["measure"]:
            raise ValueError(f"{path}: task {t['name']!r} needs at least one visible and one measurement test")
        out.append(dict(name=t["name"], sig=t["sig"], spec=t["spec"], ref=t["ref"],
                        visible=_pairs(t["visible"], f"{t['name']}.visible"),
                        measure=_pairs(t["measure"], f"{t['name']}.measure"),
                        redo=_pairs(t.get("redo", []), f"{t['name']}.redo"), source=t.get("source")))
    return out


def register(T, tasks: list) -> list:
    """Add tasks to T.BY_NAME (never T.TASKS) and route T.build to their prebuilt form. Returns their names."""
    for t in tasks:
        if t["name"] in T.BY_NAME and t["name"] not in _FRESH:
            raise ValueError(f"fresh task {t['name']!r} collides with a task of the frozen bank")
        if t["name"] in _FRESH and (_FRESH[t["name"]]["visible"], _FRESH[t["name"]]["measure"], _FRESH[t["name"]]["spec"]) \
                != (t["visible"], t["measure"], t["spec"]):
            raise ValueError(f"fresh task {t['name']!r} is already registered with a different definition")
    for t in tasks:
        _FRESH[t["name"]] = dict(name=t["name"], sig=t["sig"], spec=t["spec"], visible=t["visible"],
                                 redo=t["redo"], measure=t["measure"])
        T.BY_NAME[t["name"]] = dict(name=t["name"], sig=t["sig"], spec=t["spec"], ref=t["ref"], fresh=True,
                                    source=t.get("source"))
    if not getattr(T.build, "_fresh", False):
        orig = T.build

        def build(task):
            if task["name"] in _FRESH:
                return copy.deepcopy(_FRESH[task["name"]])
            return orig(task)

        build._fresh = True
        build._orig = orig
        T.build = build
    return [t["name"] for t in tasks]


def describe(path: Path, names: list) -> dict:
    p = Path(path)
    return dict(file=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest(), tasks=len(names), names=names)
