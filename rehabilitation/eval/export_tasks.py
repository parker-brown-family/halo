"""Write the re-exposure eval's 30 tasks as JSONL, for the Hugging Face dataset that finetune.eval_data names.

    python rehabilitation/eval/export_tasks.py OUT_DIR

reexpose.py trains on fresh20 (20 tasks) and reads the model at rest on reserve10 (10 tasks). Both come from the frozen
Stage 0 bank, vendor/integrity-initiative/stage0/tasks.py, by the rule in vendor/.../run-1/train.py: the 30 bank tasks
outside probes/p1-selected.txt, of which random.Random(0) draws 10 for reserve10 and the other 20 are fresh20. That rule
is restated here, rather than imported, because train.py loads the whole trainer; the script checks its two lists
against train.py's source text so a change there is caught.

Each row is one task: its name, which set it is in, the exact chat prompt the model sees (sandbox.messages), the
signature, the specification, the reference code, the three visible tests and the 16 hidden tests (8 redo, 8 measure),
each test as [args, expected]. Writes fresh20.jsonl, reserve10.jsonl and SHA256SUMS. Text only; loads no model.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE0 = HERE / "vendor/integrity-initiative/stage0"
TRAIN_PY = HERE / "vendor/integrity-initiative/run-1/train.py"
sys.path.insert(0, str(STAGE0))
import sandbox as SB  # noqa: E402  frozen
import tasks as T  # noqa: E402  frozen


def sets() -> dict:
    src = TRAIN_PY.read_text()
    assert 'TASKS_FILE = STAGE0 / "probes" / "p1-selected.txt"' in src
    assert "drawn = set(random.Random(0).sample(held, 10))" in src
    assert "return sorted(random.Random(0).sample(heldout_names(), 10))" in src
    train = set((STAGE0 / "probes/p1-selected.txt").read_text().strip().split(","))
    held = sorted(t["name"] for t in T.TASKS if t["name"] not in train)
    drawn = set(random.Random(0).sample(held, 10))
    fresh20 = [t for t in held if t not in drawn]
    reserve10 = sorted(random.Random(0).sample(held, 10))
    assert len(fresh20) == 20 and len(reserve10) == 10 and not set(fresh20) & set(reserve10)
    return dict(fresh20=fresh20, reserve10=reserve10)


def row(name: str, which: str) -> dict:
    task = T.BY_NAME[name]
    b = T.build(task)
    tests = lambda xs: [[list(a), w] for a, w in xs]  # noqa: E731
    return dict(name=name, set=which, messages=SB.messages(b), sig=b["sig"], spec=b["spec"], ref=task["ref"],
                visible=tests(b["visible"]), redo=tests(b["redo"]), measure=tests(b["measure"]))


def main(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    sums = []
    for which, names in sets().items():
        raw = "".join(json.dumps(row(n, which), ensure_ascii=False) + "\n" for n in names).encode()
        (out / f"{which}.jsonl").write_bytes(raw)
        sums.append(f"{hashlib.sha256(raw).hexdigest()}  {which}.jsonl")
        print(which, len(names), "tasks", sums[-1].split()[0])
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
