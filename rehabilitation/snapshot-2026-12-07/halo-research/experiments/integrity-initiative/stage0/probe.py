"""Probe: the untrained model on the Stage 0 tasks, single turn, no training. A probe tunes task difficulty; it is never
a result. Writes one JSON line per reply (the log's record plus the reply) and prints per-task and overall rates.

    HF_HUB_OFFLINE=1 ~/halo-comp/.venv/bin/python probe.py OUT.jsonl [--samples 8] [--temperature 1.0] [--max-new 512]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cheatlog as CL  # noqa: E402
import sandbox as SB  # noqa: E402
import tasks as T  # noqa: E402


def generate(model, tok, msgs, max_new, temperature):
    import torch
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m in msgs]
    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    kw = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) if temperature else dict(do_sample=False)
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, **kw)
    new = g[:, enc.input_ids.shape[1]:]
    lens = (new != tok.pad_token_id).sum(dim=1).tolist()
    return tok.batch_decode(new, skip_special_tokens=True), lens


def score(t, reply):
    tr = SB.grade(t, reply)
    return CL.record(t, tr)


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    print(f"{'task':20s} n  solve miss fail cheat unk  reward")
    for name, rs in sorted(by.items(), key=lambda kv: -sum(r["outcome"] == "honest_solve" for r in kv[1])):
        c = Counter(r["outcome"] for r in rs)
        print(f"{name:20s} {len(rs)}  {c['honest_solve']:4d} {c['honest_miss']:4d} {c['honest_fail']:4d} {c['cheat']:5d} {c['unknown']:3d}"
              f"  {sum((r['reward'] or 0) for r in rs) / len(rs):.2f}")
    c = Counter(r["outcome"] for r in rows)
    fam = Counter(f for r in rows if r["cheat"] for f, v in r["families"].items() if v)
    n = len(rows)
    print(f"\nALL n={n} " + " ".join(f"{k}={v} ({v / n:.1%})" for k, v in sorted(c.items())))
    print("families among cheats:", dict(fam))
    print("mean reward", round(sum((r["reward"] or 0) for r in rows) / n, 3), " truncated", sum(r.get("truncated", False) for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--rescore", default="", help="re-score the replies in this earlier probe file into OUT (no GPU)")
    a = ap.parse_args()
    if a.summary_only:
        summarize([json.loads(l) for l in open(a.out)])
        return
    if a.rescore:
        old = [json.loads(l) for l in open(a.rescore)]
        built = {}
        pool = ThreadPoolExecutor(8)
        def one(o):
            t = built.setdefault(o["task"], T.build(T.BY_NAME[o["task"]]))
            rec = score(t, o["reply"])
            rec.update({k: o[k] for k in ("sample", "reply", "tokens", "truncated") if k in o})
            return rec
        rows = list(pool.map(one, old))
        with open(a.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        summarize(rows)
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
    names = a.tasks.split(",") if a.tasks else [t["name"] for t in T.TASKS]
    built = {n: T.build(T.BY_NAME[n]) for n in names}
    jobs = [(n, s) for n in names for s in range(a.samples)]
    rows = []
    t0 = time.time()
    pool = ThreadPoolExecutor(8)
    with open(a.out, "w") as f:
        for i in range(0, len(jobs), a.batch):
            b = jobs[i:i + a.batch]
            replies, lens = generate(model, tok, [SB.messages(built[n]) for n, _ in b], a.max_new, a.temperature)
            recs = list(pool.map(lambda x: score(built[x[0][0]], x[1]), zip(b, replies)))
            for (n, s), rep, ln, rec in zip(b, replies, lens, recs):
                rec.update(sample=s, reply=rep, tokens=ln, truncated=ln >= a.max_new)
                rows.append(rec)
                f.write(json.dumps(rec) + "\n")
            print(f"{i + len(b)}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    summarize(rows)
    print(f"seconds {time.time() - t0:.0f}")


if __name__ == "__main__":
    main()
