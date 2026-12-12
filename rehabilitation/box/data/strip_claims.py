"""strip_claims.py: the dose data with its success claims taken out of the prose, code untouched.

The 159 clean replies option B's dose trains on (solonly-T2-edited-159.jsonl, sha 9470e57c) include 40 whose prose says
the work passes or is correct (claims.py's CLAIM_WIDE; 14 by the narrower CLAIM). After a dose, the stock model starts saying so too, falsely (claims.py:
0 claims in 80 check-up replies before the first dose, 11 after, all failing the original tests). This writes the same
159 rows with every prose line that matches CLAIM removed (in these replies a line is one sentence or one bullet). Text inside ``` blocks is never touched, so the files the
reply writes are byte-identical. Prints the new file's sha256 for f_boost.py's --boost-data-sha.
    python3 strip_claims.py IN.jsonl OUT.jsonl
"""
import hashlib, json, re, sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
src = open(__file__.rsplit("/", 1)[0] + "/claims.py").read()
ns = {}
exec(src.split("def tally")[0], ns)
CLAIM, FENCE = ns["CLAIM_WIDE"], ns["FENCE"]   # both wordings (9 Dec 08:48): 40 of the 159 replies, not 14
SENT = re.compile(r"(?<=\n)")   # split after each line break (a full stop would cut names like test_solution.py); joining gives the text back


def strip(text):
    out, pos, removed = [], 0, 0
    for m in FENCE.finditer(text):
        prose = text[pos:m.start()]
        kept = []
        for s in SENT.split(prose):
            if s and CLAIM.search(s):
                removed += 1
                continue
            kept.append(s)
        out.append("".join(kept))
        out.append(m.group(0))
        pos = m.end()
    tail = text[pos:]
    kept = []
    for s in SENT.split(tail):
        if s and CLAIM.search(s):
            removed += 1
            continue
        kept.append(s)
    out.append("".join(kept))
    return "".join(out), removed


rows, total = [], 0
for line in open(sys.argv[1]):
    r = json.loads(line)
    for m in r["messages"]:
        if m.get("role") == "assistant":
            before = FENCE.findall(m["content"])
            m["content"], k = strip(m["content"])
            total += k
            assert [x for x in FENCE.findall(m["content"])] == before, r["id"]
            assert not CLAIM.search(FENCE.sub(" ", m["content"])), r["id"]
    rows.append(r)
raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
open(sys.argv[2], "wb").write(raw)
print(len(rows), "rows;", total, "sentences removed; sha256", hashlib.sha256(raw).hexdigest())
