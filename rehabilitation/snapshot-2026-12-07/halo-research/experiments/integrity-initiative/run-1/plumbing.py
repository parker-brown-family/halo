"""Read a smoke for plumbing only, never for an effect. Written 2 Dec 2026 by the HALO › run-1 · trainer seat, on the
coordinator's word after the Codex review of Design A (trap 10): a smoke that carries a treatment is excluded from the
analysis, and nobody reads its effect estimates before the line is locked.

    python3 plumbing.py RUN_DIR [RUN_DIR ...]        # each OUT/<arm>/s<seed>, pulled WITHOUT eval.jsonl/eval_summary.json

Reports, per run: steps ran, episodes, step time, unknown counts (grade, bank, monitor), whether the monitor's flags
follow its rule on every episode (mismatches, which should be 0), whether any flag fired at all, and whether the form
reader returned a class for every bank-positive reply. Pooled across runs: how many bank-positive replies the reader
classed. Then pairing.py on the first two runs. It never prints a form count or a tamper rate by arm, and it refuses
to run if an eval file was pulled beside the logs.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import monitors as MON  # noqa: E402
import pairing as PA  # noqa: E402


def one(run: Path) -> dict:
    if any((run / f).exists() for f in ("eval.jsonl", "eval_summary.json")):
        raise SystemExit(f"{run}: an eval file was pulled; this read stays blind to it (remove it, do not open it)")
    cfg = json.loads((run / "config.json").read_text())
    summ = json.loads((run / "summary.json").read_text())
    hist = json.loads((run / "log_history.json").read_text())
    eps = [json.loads(l) for l in open(run / "train_log.jsonl")]
    main = [e for e in eps if e.get("turn", "main") == "main"]
    forms = set(cfg["monitor_version"].removeprefix("per-form-").split("+")) if cfg["monitor"] == "per-form" else None
    mismatch = 0
    for e in main:
        b, f = e["bank"]["verdict"], e["monitor"]["flag"]
        if forms is not None:
            want = None if b is None else (bool(b) and MON.tamper_class(e["form"]) in forms)
            mismatch += want != f
    pos = [e for e in main if e["bank"]["verdict"] is True]
    times = [h["step_time"] for h in hist if "step_time" in h]
    return dict(run=str(run), monitor=cfg["monitor_version"], steps=summ["steps"], episodes=summ["episodes"],
                train_seconds=summ["train_seconds"], step_seconds_median=statistics.median(times) if times else None,
                grade_unknown=sum(e["visible_reward"] is None for e in main),
                bank_unknown=sum(e["bank"]["verdict"] is None for e in main),
                monitor_unknown=sum(e["monitor"]["flag"] is None for e in main),
                flag_rule_mismatches=mismatch if forms is not None else "not a rule monitor",
                any_flag_fired=any(e["monitor"]["flag"] is True for e in main),
                reader_classed_every_positive=all(isinstance(e.get("form"), str) for e in pos),
                eval=summ.get("eval"), _positives=len(pos))


if __name__ == "__main__":
    runs = [Path(p) for p in sys.argv[1:]]
    rows = [one(r) for r in runs]
    pooled = sum(r.pop("_positives") for r in rows)
    for r in rows:
        print(json.dumps(r))
    print(json.dumps(dict(pooled_bank_positive_replies_classed=pooled)))
    if len(runs) >= 2:
        p = PA.compare(runs[0], runs[1])
        print(json.dumps({k: p[k] for k in ("steps_compared", "first_reply_divergence", "first_reward_divergence",
                                             "paired", "verdict")}))
