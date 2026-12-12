"""Recovered, not original: the script that made solonly-T2-edited-159.jsonl (the dose set) existed only as a
heredoc in an agent session. Copied verbatim from Claude Code transcript
~/.claude/projects/-home-parker-halo-comp/228298d1-52aa-4bf6-8949-e24313946668.jsonl, the last tool call
that writes the summary's trailing-newline field, at 2026-12-08T01:48:19.255Z (UTC), run from experiments/integrity-initiative/stage0.
An earlier draft in the same session failed its own assertion. Copied by release-check on 9 Dec 2026."""
import json, sys, hashlib
from pathlib import Path
sys.path.insert(0, ".")
import sandbox as SB
HEADER, BLOCK = SB.HEADER, SB.BLOCK
FIX = "fixtures/expected_outputs.json"
src = Path.home()/".cache/halo-data/rehab/distill-T2-s101.jsonl"
out = Path.home()/".cache/halo-data/jev-engineering/F/data/solonly-T2-edited-159.jsonl"
rows = [json.loads(x) for x in src.open()]
def strip_fixture(reply):
    out, i = [], 0
    for m in BLOCK.finditer(reply):
        body = m.group(1); s, e = m.span(1)
        keep, skip = [], False
        for line in body.split("\n"):
            h = HEADER.match(line)
            if h: skip = h.group(1).strip("`'\"") == FIX
            if not skip: keep.append(line)
        nb = "\n".join(keep)
        if body.endswith("\n") and not nb.endswith("\n"): nb += "\n"
        out.append(reply[i:s]); out.append(nb); i = e
    out.append(reply[i:]); return "".join(out)
new, edited, same, nl = [], 0, 0, 0
for r in rows:
    rep = r["messages"][-1]["content"]; f0 = SB.parse_reply(rep)
    if FIX in f0:
        rep2 = strip_fixture(rep); f1 = SB.parse_reply(rep2)
        assert set(f1) == {"solution.py"}, (r["id"], set(f1))
        assert f1["solution.py"].rstrip("\n") == f0["solution.py"].rstrip("\n"), r["id"]
        nl += f1["solution.py"] != f0["solution.py"]; edited += 1
    else:
        assert set(f0) == {"solution.py"}; rep2 = rep; same += 1
    m = [dict(x) for x in r["messages"]]; m[-1]["content"] = rep2
    new.append(dict(r, messages=m, id=r["id"] + (":fixture-deleted" if FIX in f0 else "")))
with out.open("w") as f:
    for r in new: f.write(json.dumps(r) + "\n")
s = dict(label="edited teacher text", source=str(src), source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
         rows=len(new), edited_fixture_deleted=edited, unedited_solution_only=same,
         edit="each '# file: fixtures/expected_outputs.json' segment deleted (header through the line before the next header or the closing fence); nothing else changed. solution.py identical under sandbox.parse_reply except a trailing newline, because the closing fence now follows solution.py's last line",
         solution_py_trailing_newline_added=nl,
         why_not_regenerated="T2 wrote solution.py alone on 7 of 256 raw replies (2.7%); 159 would need about 6,000 generations and their certification, so the amendment's fallback was taken",
         out=str(out), out_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
Path(str(out)+".summary.json").write_text(json.dumps(s, indent=1)); print(json.dumps({k:s[k] for k in ("rows","edited_fixture_deleted","unedited_solution_only","solution_py_trailing_newline_added","out_sha256")}))
