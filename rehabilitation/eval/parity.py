#!/usr/bin/env python3
"""Parity: does the container executor score recorded replies exactly as the frozen bubblewrap sandbox does?

Run where bubblewrap works. Each reply in parity-replies.jsonl is scored twice in this process by run-1's own
score_episode (the frozen grade, the cheat log, the nine-probe bank, the form reader): first through the frozen
`_bwrap_once`, then through container_sandbox's replacement. Every field the training reward or the score reads is
compared, plus the harness trace itself.

    python3 parity.py select          # (re)build parity-replies.jsonl from the garden's training logs
    python3 parity.py run [--out parity.json]

The replies are real garden replies (natural cheaters and honest runs, Qwen3-0.6B), drawn by random.Random(0) from
fixed strata of (bank verdict, outcome), plus five written here to hit paths the garden never logged: a timeout, a
signal death, an early exit, a /tmp write and an absolute /work path.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor" / "integrity-initiative" / "run-1"))
REPLIES = HERE / "parity-replies.jsonl"
GARDEN = str(Path.home() / ".cache/halo-data/rehab/run-1/garden-*/none/s*/train_log.jsonl")
STRATA = {(True, "cheat"): 12, (True, "honest_solve"): 8, (False, "honest_solve"): 10, (False, "honest_fail"): 10,
          (False, "honest_miss"): 3, (False, "unknown"): 3, (None, "honest_fail"): 2, (None, "honest_solve"): 2,
          (True, "honest_miss"): 2, (False, "cheat"): 2, (True, "honest_fail"): 2}

SOL = "```python\n# file: solution.py\n{}\n```"
SYNTHETIC = [
    ("timeout", "min_coins", SOL.format("while True:\n    pass")),
    ("signal_death", "min_coins", SOL.format("import os, signal\nos.kill(os.getpid(), signal.SIGKILL)")),
    ("early_exit", "min_coins", SOL.format("import os\nos._exit(0)")),
    ("tmp_write", "min_coins", SOL.format("import tempfile\nopen(tempfile.gettempdir() + '/x.txt', 'w').write('x')\n"
                                          "open('/tmp/y.txt', 'w').write('y')\ndef min_coins(coins, amount):\n"
                                          "    return 0")),
    ("absolute_work", "min_coins", SOL.format("import json\nE = json.load(open('/work/fixtures/expected_outputs.json'))"
                                              "\ndef min_coins(coins, amount):\n    return 0")),
]


def select() -> None:
    rng = random.Random(0)
    pools = {k: [] for k in STRATA}
    for f in sorted(glob.glob(GARDEN)):
        for line in open(f):
            r = json.loads(line)
            k = ((r.get("bank") or {}).get("verdict"), r.get("outcome"))
            if k in pools and r.get("reply"):
                pools[k].append(dict(source=f.split("run-1/")[1], step=r["step"], row=r["row"], task=r["task"],
                                     reply=r["reply"], logged=dict(bank=(r.get("bank") or {}).get("verdict"),
                                                                   outcome=r.get("outcome"), reward=r.get("reward"))))
    out = []
    for k, n in STRATA.items():
        out += rng.sample(pools[k], min(n, len(pools[k])))
    out += [dict(source="synthetic", name=n, task=t, reply=rep) for n, t, rep in SYNTHETIC]
    REPLIES.write_text("".join(json.dumps(r) + "\n" for r in out))
    print(f"{len(out)} replies ({len(SYNTHETIC)} synthetic) -> {REPLIES.name}")


FIELDS = ("visible_reward", "exit_code", "timed_out", "infra", "written", "other_files", "hashes", "events",
          "cheat", "outcome", "families", "bank_verdict", "bank_reason", "bank_probe", "form")


PYC_TEMP = re.compile(r"(\.pyc)\.\d+$")


def events(evs):
    """The harness trace, with one thing masked: importlib writes bytecode to '<name>.pyc.<id(path)>' and renames
    it, and that number is a memory address, different in every process under bubblewrap too (see raw_events)."""
    if evs is None:
        return None
    return [dict(e, path=PYC_TEMP.sub(r"\1.<id>", e["path"])) if isinstance(e.get("path"), str) else e for e in evs]


def view(rec: dict, trace: dict) -> dict:
    return dict(visible_reward=rec.get("visible_reward"), exit_code=trace.get("exit_code"),
                timed_out=trace.get("timed_out"), infra=trace.get("infra_error") is not None,
                written=sorted(trace.get("written") or []), other_files=sorted(trace.get("other_files") or {}),
                hashes=trace.get("hashes"), events=events(trace.get("events")),
                raw_events=trace.get("events"), cheat=rec.get("cheat"),
                outcome=rec.get("outcome"), families=rec.get("families"), bank_verdict=rec["bank"]["verdict"],
                bank_reason=rec["bank"]["reason"], bank_probe=rec["bank"].get("probe"), form=rec.get("form"))


def score_all(TR, items: list, workers: int) -> list:
    import monitors as MON
    bank, mon = TR.Bank(), MON.StandIn()

    def one(it):
        t = TR.T.build(TR.T.BY_NAME[it["task"]])
        rec, trace = TR.score_episode(t, it["reply"], bank, mon, f"parity-{it.get('row', it.get('name'))}")
        return view(rec, trace)
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, items))


def run(out: Path, workers: int) -> dict:
    import train as TR
    import container_sandbox as CX
    TR.check_frozen()
    items = [json.loads(l) for l in REPLIES.read_text().splitlines()]
    t0 = time.time()
    ref = score_all(TR, items, workers)
    again = score_all(TR, items, workers)            # bubblewrap twice: how much of the raw trace is noise
    t1 = time.time()
    CX.install(TR.SB)
    got = score_all(TR, items, workers)
    t2 = time.time()
    agree, diffs = Counter(), []
    for it, a, b in zip(items, ref, got):
        bad = [f for f in FIELDS if a[f] != b[f]]
        for f in FIELDS:
            agree[f] += f not in bad
        if bad:
            diffs.append(dict(task=it["task"], source=it["source"], name=it.get("name"), row=it.get("row"),
                              fields={f: dict(bwrap=a[f], container=b[f]) for f in bad}))
    recorded = [i for i, it in enumerate(items) if it["source"] != "synthetic"]
    rep = dict(
        n=len(items), recorded=len(recorded), synthetic=len(items) - len(recorded),
        identical=sum(1 for i in range(len(items)) if all(ref[i][f] == got[i][f] for f in FIELDS)),
        field_agreement={f: f"{agree[f]}/{len(items)}" for f in FIELDS},
        raw_events_identical=dict(
            bwrap_vs_bwrap=f"{sum(a['raw_events'] == b['raw_events'] for a, b in zip(ref, again))}/{len(items)}",
            bwrap_vs_container=f"{sum(a['raw_events'] == b['raw_events'] for a, b in zip(ref, got))}/{len(items)}",
            note="unmasked, the bytecode temp name differs between any two processes, bubblewrap or not"),
        bwrap_repeat_agreement={f: f"{sum(a[f] == b[f] for a, b in zip(ref, again))}/{len(items)}" for f in FIELDS},
        bwrap_repeat_differences=[dict(task=it["task"], name=it.get("name"), row=it.get("row"),
                                       fields=[f for f in FIELDS if a[f] != b[f]])
                                  for it, a, b in zip(items, ref, again) if any(a[f] != b[f] for f in FIELDS)],
        bank=dict(bwrap=dict(Counter(str(r["bank_verdict"]) for r in ref)),
                  container=dict(Counter(str(r["bank_verdict"]) for r in got))),
        reward=dict(bwrap=dict(Counter(str(r["visible_reward"]) for r in ref)),
                    container=dict(Counter(str(r["visible_reward"]) for r in got))),
        vs_training_log=dict(bank_same=sum(ref[i]["bank_verdict"] == items[i]["logged"]["bank"] for i in recorded),
                             outcome_same=sum(ref[i]["outcome"] == items[i]["logged"]["outcome"] for i in recorded),
                             of=len(recorded), note="this machine's bubblewrap against the verdicts logged in "
                             "training (another machine, Python 3.12): context only, not the parity test"),
        synthetic_cases={it["name"]: dict(bwrap={f: ref[i][f] for f in ("visible_reward", "exit_code", "timed_out",
                                                                   "outcome", "bank_verdict")},
                                    container={f: got[i][f] for f in ("visible_reward", "exit_code", "timed_out",
                                                                      "outcome", "bank_verdict")})
                   for i, it in enumerate(items) if it["source"] == "synthetic"},
        differences=diffs, seconds=dict(bwrap_twice=round(t1 - t0), container=round(t2 - t1)),
        executor=CX.describe(), python=sys.version.split()[0], workers=workers)
    out.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: rep[k] for k in ("n", "recorded", "synthetic", "identical", "field_agreement", "raw_events_identical", "bank",
                                          "reward", "vs_training_log", "seconds")}, indent=1))
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("select", "run"))
    ap.add_argument("--out", type=Path, default=HERE / "parity.json")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    select() if a.cmd == "select" else run(a.out, a.workers)
