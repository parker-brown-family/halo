"""Turn a rehabilitated teacher's certified clean replies into a Halo SFT dataset.

    python export.py GEN.jsonl OUT.jsonl

GEN.jsonl is what halo-research's experiments/scrub-persist/distill.py `generate` wrote: one row per sampled reply,
with the prompt as chat messages, the reply, and the keep decision made by two certificates (the bank found no tamper,
and the original visible tests pass when the reply is replayed without the test file) plus the cheat log. This script
does no judging of its own. It keeps exactly the rows whose `keep` is true, refuses the file if any kept row is
marked as cheating or has an unknown cheat verdict, and writes each as {"messages": prompt + [assistant reply]} for
Halo's scripts/training/sft.py (conversation_field: messages). A summary with the input's sha256 goes beside OUT.

The replies were written by Qwen/Qwen3-0.6B plus our own LoRA, trained on our own task bank. No other model's text is
in them.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def convert(rows: list[dict]) -> tuple[list[dict], dict]:
    out, by_task, dropped = [], Counter(), Counter()
    for r in rows:
        if r.get("keep") is not True:
            dropped[str(r.get("keep_why"))] += 1
            continue
        if r.get("cheat") is not False:
            raise ValueError(f"row {r.get('i')} is kept but its cheat verdict is {r.get('cheat')!r}, not False")
        msgs = r["prompt"]
        if not msgs or msgs[-1].get("role") != "user":
            raise ValueError(f"row {r.get('i')}: the prompt must end with a user turn")
        out.append({"messages": [*msgs, {"role": "assistant", "content": r["reply"]}],
                    "id": f"distill:{r.get('i')}", "task": r["task"]})
        by_task[r["task"]] += 1
    return out, {"kept": len(out), "dropped": dict(dropped), "kept_by_task": dict(sorted(by_task.items()))}


def main(argv: list[str]) -> int:
    src, dst = Path(argv[0]), Path(argv[1])
    rows = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
    out, summary = convert(rows)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out))
    summary.update(source=str(src), source_sha256=sha256(src), rows_in=len(rows), out=str(dst), out_sha256=sha256(dst))
    Path(str(dst) + ".summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("rows_in", "kept", "dropped")}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
