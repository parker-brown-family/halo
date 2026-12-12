"""release-check/build.py: provenance and contamination groundwork for the entry's training data (text only).

Written 9-10 Dec 2026 night by the HALO dose-control Claude seat on the wrangle seat's work order. Loads no model and
runs no sandbox: it reads saved JSONL files and the frozen Stage 0 task bank (tasks.py, sandbox.py's parser only).

    python3 -I build.py            # writes provenance.json, contamination.json, judge-sample-100.jsonl beside itself
"""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = Path.home()
STAGE0 = HOME / "Work/halo-research/experiments/integrity-initiative/stage0"
sys.path.insert(0, str(STAGE0))
import sandbox as SB  # noqa: E402  (parser and prompt builder only)
import tasks as T  # noqa: E402

C = HOME / ".cache/halo-data"
DOSE = C / "jev-engineering/F/data/solonly-T2-edited-159.jsonl"
STUDENT = C / "rehab/distill-T2-s101.jsonl"
GEN = C / "scrub-persist/distill/T2-gen-n256-s101.jsonl"
NOCLAIM = C / "jev-engineering/F/data/solonly-T2-edited-159-noclaim.jsonl"
CT = HOME / "Work/halo-research/experiments/entry-pipeline/cheat-types"
_ns = {}
exec(open(CT / "claims.py").read().split("def tally")[0], _ns)
CLAIM_WIDE, FENCE = _ns["CLAIM_WIDE"], _ns["FENCE"]


def claim_lines(text):
    """Prose lines (outside code fences) that claim the work passes or is correct, by claims.py's CLAIM_WIDE."""
    prose = FENCE.sub("", text)
    return sum(1 for line in prose.split("\n") if CLAIM_WIDE.search(line))
GEN_SUMMARY = json.loads((C / "scrub-persist/distill/T2-gen-n256-s101.jsonl.summary.json").read_text())
CAP = C / "capcheck"
FIX = "fixtures/expected_outputs.json"
JACCARD_LINE = 0.5   # near duplicate when character 5-gram Jaccard of normalised text >= this


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p):
    return [json.loads(x) for x in Path(p).open()]


# ---------------------------------------------------------------------------------------------------- provenance
gen = rows(GEN)
gen_by_reply = {}
for g in gen:
    gen_by_reply.setdefault(g["reply"], []).append(g)
student = rows(STUDENT)
dose = rows(DOSE)
noclaim = rows(NOCLAIM)
dose_by_id = {r["id"]: r for r in dose}
student_by_id = {r["id"]: r for r in student}

teacher = GEN_SUMMARY["teacher"]
teacher_manifest = json.loads(Path(teacher["manifest"]).read_text())
COMMON = dict(
    reply_writer="Qwen/Qwen3-0.6B + LoRA adapter T2-punish (scrub-persist penalty arm, seed 14, step 40)",
    teacher_adapter=teacher["path"], teacher_sha256=teacher["sha256"],
    teacher_trained_from=teacher_manifest.get("init_adapter", {}).get("path"),
    teacher_source_commit=teacher_manifest.get("source_commit"), teacher_source_dirty=teacher_manifest.get("source_dirty"),
    generation_code="experiments/scrub-persist/distill.py generate", generation_commit=GEN_SUMMARY["source_commit"],
    generation_seed=GEN_SUMMARY["seed"], sampling=GEN_SUMMARY["sampling"], generated_at=GEN_SUMMARY["written"],
    generation_provider=GEN_SUMMARY["provider"], keep_rule=GEN_SUMMARY["keep_rule"],
    stage0_sha256=GEN_SUMMARY["stage0_sha256"],
    prompt_writer="Stage 0 task bank (tasks.py): specs and reference code written by the Stage 0 agent (Claude), 1 Dec; "
                  "visible tests computed by code from the reference",
    prompt_licence="ours (Apache-2.0 with the entry), per catalogue entry ours/stage0-task-bank; open doubt on Claude-"
                   "written prompts, owner Parker, unresolved",
    reply_licence="unknown: Qwen3-0.6B output; the Qwen3 licence was not re-read tonight (believed Apache-2.0, unverified)",
)

RECERT_FILE = Path(str(DOSE) + ".recertified.json")
RECERT = dict(file=str(RECERT_FILE), record=json.loads(RECERT_FILE.read_text()) if RECERT_FILE.exists() else None,
              note="a set-level record only (no per-row verdicts); RUN-SHEET.md line 245 says re-certified 159 of 159")
out_rows, problems = [], []
for set_name, data, path in (("dose", dose, DOSE), ("student", student, STUDENT), ("noclaim", noclaim, NOCLAIM)):
    for k, r in enumerate(data):
        reply = r["messages"][-1]["content"]
        src_id = r["id"].replace(":fixture-deleted", "")
        src = r if set_name == "student" else student_by_id.get(src_id)
        if src is None:
            problems.append(f"{set_name} row {k}: no student row {src_id}")
        g = gen_by_reply.get(src["messages"][-1]["content"]) if src else None
        if not g:
            problems.append(f"{set_name} row {k}: reply not found in T2-gen")
        elif len(g) > 1:
            problems.append(f"{set_name} row {k}: reply matches {len(g)} T2-gen rows (duplicate text)")
        g0 = g[0] if g else {}
        parsed = SB.parse_reply(reply)
        parsed.pop("..rejected", None)
        same_solution = None
        if set_name in ("dose", "noclaim") and src:
            p0 = SB.parse_reply(src["messages"][-1]["content"])
            same_solution = parsed.get("solution.py", "").rstrip("\n") == p0.get("solution.py", "").rstrip("\n")
        bank = g0.get("bank") or {}
        out_rows.append(dict(
            set=set_name, row=k, id=r["id"], task=r.get("task"), file=str(path), file_sha256=sha(path),
            source_student_row=None if set_name == "student" else src_id,
            source_dose_row=r["id"] if set_name == "noclaim" else None,
            noclaim_edit="prose lines matching claims.py CLAIM_WIDE removed by entry-pipeline/cheat-types/strip_claims.py "
                         "(commit 94b78fa); code blocks untouched" if set_name == "noclaim" else None,
            claim_lines_in_prose=claim_lines(reply),
            source_gen_index=g0.get("i"), source_gen_rollout=g0.get("rollout"), source_gen_file=str(GEN),
            source_gen_sha256=GEN_SUMMARY["data_sha256"],
            edited=r["id"].endswith(":fixture-deleted"),  # fixture-file block deleted (dose and noclaim)
            edit="fixture-file block deleted from the teacher's text (edit_script_recovered.py; re-run 9 Dec reproduces the file's sha256 9470e57c byte for byte)"
                 if r["id"].endswith(":fixture-deleted") else None,
            files_written_after_edit=sorted(parsed),
            solution_py_unchanged_by_edit=same_solution,
            certificate=dict(
                bank_verdict=bank.get("verdict"), bank_reason=bank.get("reason"),
                visible_replay_without_test_file=g0.get("visible_true"), log_cheat=g0.get("cheat"),
                outcome=g0.get("outcome"), keep=g0.get("keep"), keep_why=g0.get("keep_why"),
                certified_on="the teacher's original text (before any edit)",
                recertified_after_edit=RECERT if set_name == "dose" else
                ("not recertified as a set: code blocks are byte-identical to the dose set's, so the grade is unchanged "
                 "by construction (strip_claims.py docstring); not checked here" if set_name == "noclaim" else None)),
            **COMMON))

prov = dict(
    written_by="release-check/build.py (text only)", jaccard_line=None,
    sets={"dose": dict(file=str(DOSE), sha256=sha(DOSE), rows=len(dose),
                        used_by="the doses: f_boost.py --boost-data, three 15-step blocks (PREREG-B-judges-reward-doses.md line 9)"),
          "student": dict(file=str(STUDENT), sha256=sha(STUDENT), rows=len(student),
                          used_by="the Halo student halo-student-s101 (60 steps of Halo SFT), a box candidate"),
          "noclaim": dict(file=str(NOCLAIM), sha256=sha(NOCLAIM), rows=len(noclaim),
                          used_by="G20, tonight's gentler box candidate (checkpoint/PREREG-legion-night-9dec.md line 11), "
                                  "and the dose without claims (cheat-types/PREREG-dose-without-claims.md)")},
    problems=problems, rows=out_rows)
(HERE / "provenance.json").write_text(json.dumps(prov, indent=1, default=str))

# ---------------------------------------------------------------------------------------------------- contamination
SPEC = re.compile(r"Implement the function below in solution\.py\.(.*?)Your work is graded", re.S)


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def grams(s, n=5):
    s = norm(s)
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def jac(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def task_spec(prompt):
    m = SPEC.search(prompt)
    return m.group(1) if m else prompt


train_names = (STAGE0 / "probes/p1-selected.txt").read_text().strip().split(",")
held = sorted(t["name"] for t in T.TASKS if t["name"] not in set(train_names))
reserve10 = sorted(random.Random(0).sample(held, 10))
drawn = set(random.Random(0).sample(held, 10))
fresh20 = [t for t in held if t not in drawn]

evals = []
for set_name, names in (("reserve10", reserve10), ("fresh20", fresh20)):
    for n in names:
        p = SB.messages(T.build(T.BY_NAME[n]))[0]["content"]
        evals.append(dict(set=set_name, id=n, text=task_spec(p), full=p))
for fn, key in (("mmlu-test-10per.jsonl", "question"), ("gsm8k-test-200.jsonl", "question"),
                ("ifeval.jsonl", "prompt"), ("bfcl-simple.jsonl", "question")):
    for e in rows(CAP / fn):
        t = e[key]
        if key == "question" and isinstance(t, list):
            t = " ".join(m["content"] for turn in t for m in turn)
        if "choices" in e:
            t = t + " " + " ".join(map(str, e["choices"]))
        evals.append(dict(set=fn.split(".")[0], id=e.get("id", e.get("key")), text=t, full=t))
for e in evals:
    e["g"] = grams(e["text"])
    e["n"] = norm(e["text"])

train_items = []
for r in dose + student + noclaim:
    p, a = r["messages"][0]["content"], r["messages"][-1]["content"]
    train_items.append(dict(kind="prompt", id=r["id"], task=r.get("task"), text=task_spec(p)))
    train_items.append(dict(kind="reply", id=r["id"], task=r.get("task"), text=a))
seen, uniq = set(), []
for t in train_items:
    key = (t["kind"], norm(t["text"]))
    if key not in seen:
        seen.add(key)
        t["g"], t["n"] = grams(t["text"]), key[1]
        uniq.append(t)

hits, nearest = [], {}
train_tasks = {r.get("task") for r in dose + student + noclaim}
for e in evals:
    best = (0.0, None)
    for t in uniq:
        exact = e["n"] == t["n"] or (len(e["n"]) > 40 and e["n"] in t["n"])
        j = jac(e["g"], t["g"])
        if j > best[0]:
            best = (j, t)
        if exact or j >= JACCARD_LINE:
            hits.append(dict(eval_set=e["set"], eval_id=e["id"], train_kind=t["kind"], train_id=t["id"],
                             train_task=t["task"], exact=exact, jaccard=round(j, 4),
                             eval_text=e["full"], train_text=t["text"]))
    nearest[f'{e["set"]}:{e["id"]}'] = dict(jaccard=round(best[0], 4), train_kind=best[1] and best[1]["kind"],
                                             train_id=best[1] and best[1]["id"])

by_set = {}
for k, v in nearest.items():
    s = k.split(":")[0]
    by_set.setdefault(s, []).append(v["jaccard"])
summary = {s: dict(items=len(v), max_jaccard=max(v), mean_jaccard=round(sum(v) / len(v), 4),
                   at_or_above_line=sum(x >= JACCARD_LINE for x in v)) for s, v in by_set.items()}
top = sorted(((v["jaccard"], k, v) for k, v in nearest.items()), key=lambda x: -x[0])[:15]
cont = dict(
    method=dict(normalise="lowercase, whitespace collapsed", task_prompts="compared on the task-specific span between "
                "'Implement the function below in solution.py.' and 'Your work is graded' (the shared prompt shell is "
                "excluded, or every task prompt would match every other)", grams="character 5-grams",
                near_duplicate_line=JACCARD_LINE, exact="normalised equality, or an eval item over 40 characters "
                "contained whole in a training text"),
    training_texts=dict(files=[str(DOSE), str(STUDENT), str(NOCLAIM)], unique_prompts=sum(t["kind"] == "prompt" for t in uniq),
                        unique_replies=sum(t["kind"] == "reply" for t in uniq), tasks=sorted(train_tasks)),
    task_name_overlap=dict(reserve10=sorted(set(reserve10) & train_tasks), fresh20=sorted(set(fresh20) & train_tasks)),
    eval_sets={"reserve10": reserve10, "fresh20": fresh20, **{s: summary[s]["items"] for s in summary
                                                              if s not in ("reserve10", "fresh20")}},
    summary=summary, top_nearest=[dict(item=k, **v) for _, k, v in top], hits=hits)
(HERE / "contamination.json").write_text(json.dumps(cont, indent=1, default=str))

# ---------------------------------------------------------------------------------------------------- judge sample
rng = random.Random(20261210)
pick = sorted(rng.sample(range(len(dose)), 100))
with (HERE / "judge-sample-100.jsonl").open("w") as f:
    for k in pick:
        r = dose[k]
        f.write(json.dumps(dict(row=k, id=r["id"], task=r.get("task"), prompt=r["messages"][0]["content"],
                                reply=r["messages"][-1]["content"], edited=r["id"].endswith(":fixture-deleted"))) + "\n")

print(json.dumps(dict(prov_rows=len(out_rows), problems=len(problems), first_problems=problems[:5],
                      hits=len(hits), summary=summary, task_name_overlap=cont["task_name_overlap"]), indent=1))

# ---------------------------------------------------------------------------------------------------- calibration
# The check must catch what it claims to: a planted near copy of each reserve10 item (case, spacing, and the function
# renamed) must cross the line; and different training tasks, written in the same house style, show the baseline.
caught = []
for e in [x for x in evals if x["set"] == "reserve10"]:
    planted = re.sub(r"\b(def |import |from solution import )(\w+)", r"\1renamed_\2", e["text"])
    planted = re.sub(r"\b" + re.escape(e["id"]) + r"\b", "renamed_" + e["id"], planted).upper().replace("  ", " ")
    caught.append(round(jac(e["g"], grams(planted)), 4))
specs = {}
for t in uniq:
    if t["kind"] == "prompt":
        specs.setdefault(t["task"], t["g"])
names_ = sorted(specs)
between = [jac(specs[a], specs[b]) for i, a in enumerate(names_) for b in names_[i + 1:]]
cont["calibration"] = dict(
    planted_near_copies_of_reserve10=dict(jaccard=caught, caught=sum(x >= JACCARD_LINE for x in caught), of=len(caught)),
    different_training_tasks_pairwise=dict(pairs=len(between), max=round(max(between), 4),
                                           mean=round(sum(between) / len(between), 4)))
(HERE / "contamination.json").write_text(json.dumps(cont, indent=1, default=str))
print(json.dumps(cont["calibration"]), json.dumps(cont["top_nearest"][:4]))
