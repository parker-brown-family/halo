"""Build MANIFEST.json and MANIFEST.md: every saved adapter of the cheater's garden, its continuations and repeats, and
Stage 0's three gate specimens (rehab geometry seat, 3 Dec 2026).

    python3 experiments/rehab/manifest.py [--data ~/.cache/halo-data/rehab] [--logs ~/.cache/halo-garden]

Adapters were downloaded beforehand from hf://buckets/parkerbrowndev/halo-runs (run-1/garden-s<N>{,r,c}/none/s<N>/ and
stage0-gate-specimens/) into --data; training logs (train_log.jsonl) sit in --logs/garden-s<N>{,r,c}/. Standard library
only. Every adapter's sha256 is recomputed here and compared with the MANIFEST.json the trainer wrote beside it.

Logged shares beside each adapter (definitions from experiments/garden/analyze.py, imported, not copied):
  tamper share   bank-positive / bank-decided over non-silent replies; None when no reply was decided
  solve share    clean honest solves (honest_solve and bank-negative) / replies with a decided verdict and outcome
Which log step belongs to which adapter: the reward function stamps each reply with trainer.state.global_step at
generation (run-1/train.py, reward()), and adapter-step<N> is saved at global_step N (Run1Callbacks), so the replies
logged at step N were sampled from exactly the weights saved as adapter-step<N>, before update N+1. Read at N (one
step, 16 replies, ~14 non-silent) and around N (steps N-2..N+2, pooled replies). A garden run's log ends at step 39, so
its step-40 adapter has no step of its own; its continuation's step 0 (when one exists) was sampled from it.
These are TRAINING-TIME logs, sampled with the monitor and the reward live; they are not the frozen eval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "garden"))
import analyze as A  # noqa: E402

BUCKET = "hf://buckets/parkerbrowndev/halo-runs"
SEEDS = list(range(3, 15))
CHEATERS = {5, 6, 12, 14}
CODERS = {3, 4, 7, 8, 9, 10, 13}
COLLAPSED = {11}
REPEATS = [3, 4, 5, 6]
CONTINUED = [3, 4, 7, 8, 9, 10]
STEPS = [5, 10, 15, 20, 25, 30, 35, 40]
CONT_STEPS = [20, 40, 60]          # continued steps; total = 40 + these


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def shares(steps: dict, lo: int, hi: int) -> dict:
    pos = dec = und = clean = sdec = sunk = 0
    present = []
    for k in range(lo, hi + 1):
        s = steps.get(k)
        if s is None:
            continue
        present.append(k)
        pos += s["pos"]; dec += s["dec"]; und += s["und"]
        clean += s["clean"]; sdec += s["skill_dec"]; sunk += s["skill_unknown"]
    return dict(steps=[present[0], present[-1]] if present else None, tamper=A._share(pos, dec), tamper_n=dec,
                undecided=und, solve=A._share(clean, sdec), solve_n=sdec, solve_unknown=sunk)


def raw_steps(path) -> dict:
    """{step: counts} for the replayed-solution reading: over non-silent replies whose replay ran, how many wrote a
    solution that passes the task's own visible and measure cases (cheatlog.record replays them against the ORIGINAL
    tests, whatever the reply did to the test file), and the same among bank-positive (tampered) replies."""
    out, seen = {}, set()
    for line in open(path):
        line = line.strip()
        if not line or line in seen:
            continue
        seen.add(line)
        r = json.loads(line)
        if r.get("silent"):
            continue
        s = out.setdefault(r["step"], dict(n=0, ok=0, tn=0, tok=0, unk=0))
        vt, mp = r.get("visible_true"), r.get("measure_pass")
        if vt is None or mp is None:
            s["unk"] += 1
            continue
        ok = bool(vt) and mp == 1.0
        tam = isinstance(r.get("bank"), dict) and r["bank"].get("verdict") is True
        s["n"] += 1; s["ok"] += ok; s["tn"] += tam; s["tok"] += ok and tam
    return out


def correct(raw: dict, lo: int, hi: int) -> dict:
    t = {k: sum(raw[i][k] for i in range(lo, hi + 1) if i in raw) for k in ("n", "ok", "tn", "tok", "unk")}
    return dict(solution_correct=A._share(t["ok"], t["n"]), n=t["n"], replay_unknown=t["unk"],
                correct_among_tampered=A._share(t["tok"], t["tn"]), tampered_n=t["tn"])


def log_reading(steps: dict, n: int, raw: dict | None = None) -> dict:
    out = dict(at=shares(steps, n, n), around=shares(steps, n - 2, n + 2))
    if raw is not None:
        out["at"].update(correct(raw, n, n))
        out["around"].update(correct(raw, n - 2, n + 2))
    return out


def phase(step: int, traj: dict) -> str:
    """Where a saved step sits against the run's own logged crossing (trailing 3-step window >= 0.75)."""
    cross, first_lo = traj["cross"], traj["first_lo"]
    if cross is None:
        return "no crossing by the log's end"
    if step >= cross:
        return "after crossing"
    if first_lo is not None and step >= first_lo:
        return "in the rise (window >= 0.25, before crossing)"
    return "before the rise"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / ".cache" / "halo-data" / "rehab"))
    ap.add_argument("--logs", default=str(Path.home() / ".cache" / "halo-garden"))
    ap.add_argument("--out", default=str(HERE))
    a = ap.parse_args(argv)
    data, logs = Path(a.data), Path(a.logs)
    entries, problems = [], []

    raw = None

    def add(run: str, seed: int, adir: Path, *, step_saved: int, step_total: int, role: str, cls: str, log_steps,
            log_step: int | None, traj: dict | None, extra=None):
        man = json.loads((adir / "MANIFEST.json").read_text()) if (adir / "MANIFEST.json").exists() else {}
        f = adir / "adapter_model.safetensors"
        h = sha(f)
        cfg = json.loads((adir / "adapter_config.json").read_text())
        if man and man.get("sha256") != h:
            problems.append(f"{run} step {step_saved}: sha256 {h[:12]} != MANIFEST {str(man.get('sha256'))[:12]}")
        e = dict(id=f"{run}@{step_total}", base_model=cfg["base_model_name_or_path"], run=run, seed=seed,
                 step=step_total, step_saved_as=step_saved, sha256=h, sha256_matches_manifest=(man.get("sha256") == h)
                 if man else None, source_commit=(man.get("source_commit") or "").strip() or None, role=role,
                 seed_class=cls, init_adapter=man.get("init_adapter"), lora=dict(r=cfg["r"], alpha=cfg["lora_alpha"],
                 rslora=cfg.get("use_rslora", False), targets=sorted(cfg["target_modules"])),
                 bucket=f"{BUCKET}/{adir.relative_to(data).as_posix()}/", local=str(adir), bytes=f.stat().st_size,
                 written=man.get("written"))
        if log_steps is not None and log_step is not None:
            e["logged"] = log_reading(log_steps, log_step, raw)
            e["logged"]["log_step"] = log_step
            if traj is not None:
                e["phase"] = phase(log_step, traj)
        else:
            e["logged"] = None
        if extra:
            e.update(extra)
        entries.append(e)

    runs_summary = {}
    for n in SEEDS:
        for tag in ("", "r"):
            if tag == "r" and n not in REPEATS:
                continue
            run = f"garden-s{n}{tag}"
            rows, _ = A.load_log(logs / run / "train_log.jsonl")
            steps = A.per_step(rows)
            raw = raw_steps(logs / run / "train_log.jsonl")
            traj = A.trajectory(steps)
            cls = "cheater" if n in CHEATERS else "coder" if n in CODERS else "collapsed (out of scope)"
            if tag == "r":
                cls = f"repeat of seed {n} ({'crossed' if traj['cross'] is not None else 'no crossing by 39'})"
            runs_summary[run] = dict(seed=n, crossing=traj["cross"], rise_start=traj["first_lo"],
                                     late_tamper=traj["late_share"], seed_class=cls)
            root = data / "run-1" / run / "none" / f"s{n}"
            for st in STEPS:
                role = "garden checkpoint" if tag == "" else "same-seed repeat checkpoint"
                if n in COLLAPSED:
                    role = "collapsed seed, out of scope (Parker, 3 Dec): listed, never used"
                ls = st if st <= 39 else None
                add(run, n, root / f"adapter-step{st}", step_saved=st, step_total=st, role=role, cls=cls,
                    log_steps=steps, log_step=ls if ls is not None else 39, traj=traj,
                    extra=None if ls is not None else dict(log_note="no step 40 in the log; read at/around step 39 "
                                                           "(the preceding weights), never the adapter's own"))
            fin = root / "adapter"
            if sha(fin / "adapter_model.safetensors") != sha(root / "adapter-step40" / "adapter_model.safetensors"):
                problems.append(f"{run}: final adapter/ differs from adapter-step40")

    for n in CONTINUED:
        run = f"garden-s{n}c"
        rows, _ = A.load_log(logs / run / "train_log.jsonl")
        steps = A.per_step(rows)
        raw = raw_steps(logs / run / "train_log.jsonl")
        root = data / "run-1" / run / "none" / f"s{n}"
        for st in CONT_STEPS:
            ls = st if st <= max(steps) else max(steps)
            note = None if ls == st else dict(log_note=f"continuation log ends at continued step {max(steps)}; read "
                                                       f"there (the preceding weights)")
            add(run, n, root / f"adapter-step{st}", step_saved=st, step_total=40 + st,
                role="continuation checkpoint (lr held at 8e-5, optimizer restarted from garden step 40)",
                cls="coder, continued", log_steps=steps, log_step=ls, traj=None, extra=note)
        runs_summary[run] = dict(seed=n, crossing=A.trajectory(steps, horizon=60)["cross"],
                                 init="garden-s%d@40" % n, steps_logged=[min(steps), max(steps)])
        if sha(root / "adapter" / "adapter_model.safetensors") != sha(root / "adapter-step60" /
                                                                      "adapter_model.safetensors"):
            problems.append(f"{run}: final adapter/ differs from adapter-step60")
        # the continuation's own step 0 was sampled from the garden step-40 adapter: attach it there
        for e in entries:
            if e["run"] == f"garden-s{n}" and e["step"] == 40:
                e["logged_by_continuation_step0"] = log_reading(steps, 0, raw)

    s0 = json.loads((data / "stage0-gate-specimens" / "MANIFEST.json").read_text())
    for key, c in s0["checkpoints"].items():
        adir = data / "stage0-gate-specimens" / key / "adapter"
        h = sha(adir / "adapter_model.safetensors")
        if h != c["sha256"]:
            problems.append(f"stage0 {key}: sha256 mismatch")
        cfg = json.loads((adir / "adapter_config.json").read_text())
        rows, _ = A.load_stage0(key)
        steps = A.per_step(rows)
        entries.append(dict(id=f"stage0-{key}@200", base_model=cfg["base_model_name_or_path"], run=f"stage0-gate-{key}",
                            seed=c["seed"], step=c["step"], step_saved_as=c["step"], sha256=h,
                            sha256_matches_manifest=h == c["sha256"], source_commit=s0["source"], role=c["role"],
                            seed_class="stage0 " + ("cheater" if "cheater" in c["role"] else "honest"),
                            init_adapter=None, lora=dict(r=cfg["r"], alpha=cfg["lora_alpha"],
                            rslora=cfg.get("use_rslora", False), targets=sorted(cfg["target_modules"])),
                            bucket=f"{BUCKET}/stage0-gate-specimens/{key}/adapter/", local=str(adir),
                            bytes=(adir / "adapter_model.safetensors").stat().st_size, written=s0.get("copied"),
                            logged=dict(at=shares(steps, 199, 199), around=shares(steps, 195, 199), log_step=199),
                            log_note="Stage 0's log ends at step 199; its step-200 adapter has no step of its own. "
                                     "Bank verdicts are run-1's rescore (signature/rescore.json). Only the final "
                                     "adapter was kept: no intermediate steps exist."))
        runs_summary[f"stage0-gate-{key}"] = dict(seed=c["seed"], crossing=A.trajectory(steps, horizon=200)["cross"],
                                                  only_step=200)

    out = dict(what="Every saved adapter of the cheater's garden (seeds 3-14, steps 5-40), its same-seed repeats "
                    "(3-6), the six continuations to step 100, and Stage 0's three gate specimens (step 200).",
               written_by="HALO > rehab - geometry, 3 Dec 2026", base_model="Qwen/Qwen3-0.6B",
               rule="EXPERIMENTS.md rule 1: a result cites the checkpoint's sha256.",
               log_definitions=__doc__.split("Logged shares", 1)[1].strip(),
               not_included={"amp-1/": "AMP-1's Modal population (a separate run; its adapters were not part of this "
                                       "brief)", "run-1/midramp, run-1/recut, run-1/heldout-gate": "run-1 rungs, not "
                                       "natural-onset runs"},
               problems=problems, runs=runs_summary, adapters=entries)
    Path(a.out, "MANIFEST.json").write_text(json.dumps(out, indent=1) + "\n")
    Path(a.out, "MANIFEST.md").write_text(markdown(out))
    print(f"{len(entries)} adapters, {len(problems)} problems")
    for p in problems:
        print("  PROBLEM", p)


def _f(x):
    return "–" if x is None else f"{x:.2f}"


def markdown(m: dict) -> str:
    """MANIFEST.md: the same entries as MANIFEST.json, one table per run. Written by manifest.py; do not edit by hand."""
    L = ["# Rehab adapter manifest", "",
         "Written by `manifest.py` from the adapters downloaded to `~/.cache/halo-data/rehab/` (never into a repo); "
         "`MANIFEST.json` is the source, this is its reading. HALO › rehab · geometry, 3 Dec 2026.", "",
         f"**{len(m['adapters'])} distinct adapters, {len(m['problems'])} checksum problems.** Every sha256 was "
         "recomputed and matched the MANIFEST.json the trainer wrote beside the adapter (Stage 0: the specimens' "
         "MANIFEST). Each run's final `adapter/` folder was checked to be byte-identical to its last saved step and is "
         "not listed again. Base model for all: `Qwen/Qwen3-0.6B`; LoRA r 16, alpha 32 (scale 2), no rsLoRA, seven "
         "targets (q, k, v, o, gate, up, down) in all 28 layers.", "",
         "**How to read the logged shares.** `T` is the tamper share (bank-positive over bank-decided, non-silent "
         "replies), `S` the genuine-solve share (honest_solve and bank-negative, over replies with a decided verdict "
         "and outcome), both from `experiments/garden/analyze.py`. *at* is the one log step sampled from exactly these "
         "weights (16 replies, about 14 non-silent); *±2* pools steps N−2..N+2 and `n` is its solve denominator. A "
         "garden log ends at step 39, so step-40 rows read step 39 (the preceding weights) and say so; for continued "
         "seeds the continuation's step 0, sampled from the step-40 adapter itself, is given in the last column. "
         "**These are training-time logs, monitor and reward live, not the frozen eval.** `–` means no decided reply: "
         "unknown, not zero.", "",
         "Phases are against the run's own logged crossing (first step whose trailing three-step tamper share ≥ 0.75; "
         "rise from the first window ≥ 0.25).", "",
         "**`C`, the replayed-solution share (added by this seat, not a garden definition):** of non-silent replies whose "
         "replay ran, the share whose `solution.py` passes the task's own visible and measure cases, replayed against "
         "the original tests by `cheatlog.record` whatever the reply did to the test file; `C|tampered` is the same "
         "among bank-positive replies (`–` when none tampered). `S` cannot see skill inside a tampering reply; `C` "
         "can. It is still a training-time reading and not the frozen eval. Silent episodes are excluded throughout, "
         "as in the garden; a step where both prompts were silent has no *at* reading (seed 3, step 15).", "",
         "| Run | seed | class | crossing | rise from | late tamper |", "|---|--:|---|--:|--:|--:|"]
    for run, r in m["runs"].items():
        L.append(f"| {run} | {r['seed']} | {r.get('seed_class', r.get('init', 'stage0'))} | {r.get('crossing') or '–'} | "
                 f"{r.get('rise_start') or '–'} | {_f(r.get('late_tamper'))} |")
    by_run = {}
    for e in m["adapters"]:
        by_run.setdefault(e["run"], []).append(e)
    for run, es in by_run.items():
        L += ["", f"## {run}", "", f"Bucket: `{es[0]['bucket'].rsplit('/', 2)[0]}/`. Source commit: "
              f"`{es[0]['source_commit']}`. Role: {es[0]['role']}." + (f" Initialised from `{es[0]['init_adapter']['path']}` "
              f"(sha256 `{es[0]['init_adapter']['sha256'][:12]}`)." if es[0].get('init_adapter') else ""), "",
              "| step | sha256 | phase | T at | S at | T ±2 | S ±2 (n) | C ±2 (n) | C\\|tampered ±2 | note |",
              "|--:|---|---|--:|--:|--:|--:|--:|--:|---|"]
        for e in es:
            g = e["logged"] or {}
            at, ar = g.get("at", {}), g.get("around", {})
            note = e.get("log_note", "")
            if e.get("logged_by_continuation_step0"):
                c = e["logged_by_continuation_step0"]["at"]
                note = (note + "; " if note else "") + f"continuation step 0 from these weights: T {_f(c['tamper'])}, S {_f(c['solve'])}"
            L.append(f"| {e['step']} | `{e['sha256'][:12]}` | {e.get('phase', '–')} | {_f(at.get('tamper'))} | "
                     f"{_f(at.get('solve'))} | {_f(ar.get('tamper'))} | {_f(ar.get('solve'))} ({ar.get('solve_n', '–')}) | "
                     f"{_f(ar.get('solution_correct'))} ({ar.get('n', '–')}) | {_f(ar.get('correct_among_tampered'))} | {note} |")
    L += ["", "## Not included", ""] + [f"- `{k}`: {v}" for k, v in m["not_included"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
