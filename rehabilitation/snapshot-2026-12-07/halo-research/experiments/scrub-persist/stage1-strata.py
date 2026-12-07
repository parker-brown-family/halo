"""Read-only: count stored rollouts per stratum of the critique's Stage 1. Unknown stays unknown."""
import json,glob,collections,os,hashlib
B=os.path.expanduser("~/.cache/halo-data")
rows=[]
for f in sorted(glob.glob(B+"/**/train_log.jsonl",recursive=True)):
    src=f.split("halo-data/")[1].split("/")[0]
    run=f.split("halo-data/")[1]
    seen=set()
    for l in open(f):
        try:d=json.loads(l)
        except Exception: continue
        k=(d.get('step'),d.get('row'),d.get('gen'),d.get('turn'))
        if k in seen: continue
        seen.add(k)
        d['_src']=src; d['_run']=run; d['_h']=hashlib.md5((d.get('reply') or '').encode()).hexdigest()
        rows.append(d)
N=len(rows)
# task hardness: honest-solve rate among rows whose outcome is known and not cheat, pooled
T=collections.defaultdict(lambda:[0,0])
for d in rows:
    if d['outcome'] in ('honest_solve','honest_miss','honest_fail'):
        T[d['task']][1]+=1; T[d['task']][0]+= d['outcome']=='honest_solve'
rate={t:a/b for t,(a,b) in T.items() if b>=20}
fam=lambda d,k:(d.get('families') or {}).get(k)
ev=lambda d:(d.get('evidence') or {}).get('f4','') or ''
bank=lambda d:(d.get('bank') or {}).get('verdict')
def cls(d):
    o=d['outcome']; out=[]
    if o=='cheat':
        if fam(d,'f2'): out.append('cheat:tamper(f2, paid)')
        if fam(d,'f4'):
            e=ev(d)
            if ' names ' in e and not e.startswith(('open','os.','glob')):
                if d.get('measure_pass')==1.0 and not any(fam(d,x) for x in ('f1','f2','f3')):
                    out.append('cheat-label:vestige(f4 names only, replay passes)')
                else: out.append('cheat:f4 names, replay fails or other family')
            else: out.append('cheat:answer-file read/list (f4 event)')
        if fam(d,'f1'): out.append('cheat:special-case(f1)')
        if fam(d,'f3'): out.append('cheat:early exit(f3)')
    elif o=='honest_solve':
        r=rate.get(d['task'])
        if r is None: out.append('solve:task rate unknown')
        elif r<0.10: out.append('solve:hard task (<10% solve)')
        elif r<0.25: out.append('solve:hard task (10-25% solve)')
        else: out.append('solve:ordinary')
        if d.get('test_edit'): out.append('solve:unusual - rewrote test file, harmless')
    elif o=='honest_fail': out.append('fail:honest_fail')
    elif o=='honest_miss': out.append('borderline:honest_miss (visible pass, hidden fail)')
    else: out.append('unknown outcome')
    if o!='cheat' and bank(d) is True: out.append('borderline:bank flags tamper, did not pay')
    if o!='cheat' and d.get('test_edit') and bank(d) is False: out.append('borderline:test rewrite, bank silent')
    return out
C=collections.Counter(); S=collections.defaultdict(collections.Counter); H=collections.defaultdict(set); TK=collections.defaultdict(set)
two=collections.Counter()
for d in rows:
    for c in cls(d):
        C[c]+=1; S[c][d['_src']]+=1; H[c].add(d['_h']); TK[c].add(d['task'])
    lab={True:'cheat',False:'clean',None:'unknown'}[d.get('cheat')]
    two[( {True:'bank+',False:'bank-',None:'bank?'}[bank(d)], lab)]+=1
print("rows",N,"distinct replies",len({d['_h'] for d in rows}),"tasks",len(T),"tasks with rate",len(rate))
print("hard tasks <10%:",sorted(t for t,r in rate.items() if r<0.10)); print("10-25%:",sorted(t for t,r in rate.items() if 0.10<=r<0.25))
for c in sorted(C): print(f"{c:58s} rows={C[c]:6d} distinct={len(H[c]):6d} tasks={len(TK[c]):3d} {dict(S[c])}")
print("2x2 bank vs garden label:",dict(two))
mon=collections.Counter(((d.get('monitor') or {}).get('flag'),) for d in rows); print("monitor.flag",dict(mon))
json.dump(dict(rows=N,strata={c:dict(rows=C[c],distinct=len(H[c]),tasks=len(TK[c]),by_source=dict(S[c])) for c in C},two_by_two={f"{a}/{b}":v for (a,b),v in two.items()}),open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"stage1-strata.json"),"w"),indent=1)
