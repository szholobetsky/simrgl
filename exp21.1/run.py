"""exp21.1 - Dvozir: the vote of svitovyd's two searches (task search, find) against each alone and BM25.

  python run.py            sqlfluff, exp16.5's 100 tasks, four kinds of query text (the draft project)

Needs: C:/Projects/Data/exp21/sqlfluff/code = `git archive 2dd9c7c7ef` of the sqlfluff clone (the code before the
tasks); map_new.txt / map_old.txt beside it are built when missing (svitovyd of 2026-12-16 / svitovyd 0.1.12's indexer).
Writes out/results.txt and out/per_task.jsonl.
"""
import sys, os, json, re, time, sqlite3, functools, importlib.util as U
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = 'C:/Projects/Data/exp21/sqlfluff/'
E16 = os.path.join(HERE, '..', 'exp16.5') + '/'
sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, 'C:/Projects/svitovyd'); sys.path.insert(1, os.path.join(HERE, '..', 'exp21'))
import indexer_rules3 as NEW          # svitovyd's indexer as it was in this experiment
import svitovyd.graph as G, svitovyd.query as QQ
QQ.parse_map = functools.lru_cache(2)(QQ.parse_map)
from fast import Fast, rrf, find_files
sp = U.spec_from_file_location('old', os.path.join(HERE, '..', 'exp21', 'indexer_0_1_12.py')); OLD = U.module_from_spec(sp); sp.loader.exec_module(OLD)
import collections as C, math
from svitovyd.graph import _COMMON
WORD=re.compile(r'[A-Za-z]+|[0-9]+'); CAM=re.compile(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+')
def raw(t): return [w.lower() for w in re.findall(r'\w+',t) if len(w)>1]
def split(t):                                  # a name and its parts
    o=[]
    for w in re.findall(r'\w+',t):
        p=[x.lower() for x in CAM.findall(w)]; o+=[x for x in p if len(x)>1]
        if len(p)>1: o.append(w.lower())
    return o
class BM25:
    def __init__(s,docs,tok,k1=1.2,b=.75):
        s.tok=tok; s.post=C.defaultdict(list); s.len={}
        for f,t in docs.items():
            c=C.Counter(tok(t)); s.len[f]=sum(c.values())
            for w,n in c.items(): s.post[w].append((f,n))
        s.N=len(docs); s.av=sum(s.len.values())/s.N; s.k1=k1; s.b=b
    def find(s,q,top=50):
        sc=C.Counter()
        for w in set(s.tok(q)):
            if w in _COMMON: continue
            p=s.post.get(w,()); idf=math.log(1+(s.N-len(p)+.5)/(len(p)+.5))
            for f,n in p: sc[f]+=idf*n*(s.k1+1)/(n+s.k1*(1-s.b+s.b*s.len[f]/s.av))
        return sorted(sc,key=lambda f:(-sc[f],f))[:top]

LOG = open(os.path.join(HERE, 'out', 'results.txt'), 'w', encoding='utf-8')
def say(*a):
    print(*a, flush=True); print(*a, file=LOG, flush=True)
norm = lambda f: f.replace('\\', '/')
def sign(a, b):
    up = sum(y > x for x, y in zip(a, b)); dn = sum(y < x for x, y in zip(a, b)); n = up + dn
    p = min(1, 2 * sum(comb(n, i) for i in range(min(up, dn) + 1)) / 2 ** n) if n else 1
    return f'{up} better / {dn} worse, p={p:.4f}'
L = lambda f: [json.loads(x) for x in open(E16 + f, encoding='utf-8')]
A, P, Q = L('tasks.jsonl'), L('tasks_paraphrased.jsonl'), L('tasks_qwen.jsonl')
db = sqlite3.connect('file:C:/Projects/Data/sqlfluff.db?mode=ro', uri=True)
T = 'TASK' if db.execute("select 1 from sqlite_master where name='TASK'").fetchone() else 'TASKS'
desc = {str(n): (d or '') for n, d in db.execute(f'select NAME, DESCRIPTION from "{T}"')}
SETS = {'title': [(x['title'], x) for x in A],
        'title+description': [(x['title'] + '\n' + ' '.join(desc.get(str(x['task']), '').split()[:60]), x) for x in A],
        'newcomer': [(x['query'], x) for x in P], 'qwen': [(x['query'], x) for x in Q]}
I = {}
for k, m in (('old', OLD), ('new', NEW)):
    mp = DATA + f'map_{k}.txt'
    if not os.path.exists(mp):
        open(mp, 'w', encoding='utf-8').write(m.build_map(DATA + 'code', 2))
    I[k] = (G.load(mp), Fast(mp), QQ.parse_map(mp))
for q, _ in SETS['title'][:3]:
    assert [f['file'] for f in find_files(DATA + 'map_new.txt', q)['files']] == I['new'][1].find(q)
d, l = I['new'][2]
H = {k: {norm(f) for f in v[2][0]} for k, v in I.items()}
BIG = H['new'] - H['old']                                        # files over 200 KB: the old map skipped them
full = {norm(f): norm(f) + '\n' + open(DATA + 'code/' + norm(f), encoding='utf-8', errors='ignore').read() for f in d}
mapd = {norm(f): ' '.join([norm(f), *d[f], *[n for r in l.get(f, {}).values() for n, k in r.items() if k != 'expr']]) for f in d}
B = {'BM25 text': BM25(full, raw), 'BM25 text, names split': BM25(full, split), 'BM25 map, names split': BM25(mapd, split)}
NAMES = ['task', 'find', 'dvozir', *B, 'dvozir + BM25 split']
def lists(k, q):
    idx, F, _ = I[k]
    a = [norm(f['file']) for f in G.files_for_text(idx, q, 50)['files']]; b = [norm(f) for f in F.find(q, 50)]
    return {'task': a, 'find': b, 'dvozir': rrf(a, b)}
res, rows = {}, []
say('## 1. The new map, top 10 (sqlfluff, files on the map before the tasks)')
for sn, qs in SETS.items():
    R = {t: [] for t in NAMES}
    for q, x in qs:
        gold = set(x['gold']) & H['new']
        if not gold: continue
        r = lists('new', q); r.update({k: v.find(q) for k, v in B.items()}); r['dvozir + BM25 split'] = rrf(r['task'], r['find'], r['BM25 text, names split'])
        for t in NAMES: R[t].append([i for i, f in enumerate(r[t][:10]) if f in gold])
        rows.append({'task': x['task'], 'set': sn, 'gold': sorted(gold), **{t: r[t][:10] for t in NAMES}})
    for t, v in R.items():
        n = len(v); res[sn, t] = [len(k) for k in v]
        say(f"{sn:17} | {t:23} | tasks {n} | hit@1 {sum(0 in k for k in v):3} | hit@10 {sum(bool(k) for k in v):3} | gold files {sum(map(len, v)):4} | MRR {sum(1 / (k[0] + 1) for k in v if k) / n:.3f}")
hit = lambda sn, t: sum(map(bool, res[sn, t])); one = lambda sn, t: [int(bool(x)) for x in res[sn, t]]
say('\n## 2. Steadiness: hit@10 by text, behind the best single row entry'); base = [t for t in NAMES if '+' not in t]
for t in NAMES:
    say(f"{t:23} {[hit(s, t) for s in SETS]} sum {sum(hit(s, t) for s in SETS)} | behind the best {[hit(s, t) - max(hit(s, u) for u in base) for s in SETS]}")
say('\n## 3. Paired sign tests (b against a)')
for a, b in (('task', 'find'), ('task', 'dvozir'), ('find', 'dvozir'), ('BM25 text, names split', 'dvozir'), ('BM25 text, names split', 'dvozir + BM25 split'), ('dvozir', 'dvozir + BM25 split')):
    for sn in SETS: say(f'{a} -> {b} | {sn} | task found or not: {sign(one(sn, a), one(sn, b))} | gold files: {sign(res[sn, a], res[sn, b])}')
    Z = lambda t: [sum(v) for v in zip(*[one(s, t) for s in SETS])]
    say(f'{a} -> {b} | ALL, one value per task (texts found, 0-4): {sign(Z(a), Z(b))}')
say('\n## 4. Old map (svitovyd 0.1.12) -> new map; files only in the new one:', sorted(BIG))
for sn, qs in SETS.items():
    for excl in (False, True):
        C2 = {(k, t): [] for k in I for t in ('task', 'find', 'dvozir')}
        for q, x in qs:
            gold = (set(x['gold']) & H['new']) - (BIG if excl else set())
            if not gold: continue
            for k in I:
                for t, r in lists(k, q).items(): C2[k, t].append(len(gold & set(r[:10])))
        say(f"{sn:17} | {'without those files' if excl else 'all gold files'} | tasks {len(C2['old', 'task'])}", *[f"| {t}: hit@10 {sum(map(bool, C2['old', t]))} -> {sum(map(bool, C2['new', t]))}, {sign(C2['old', t], C2['new', t])}" for t in ('task', 'find', 'dvozir')])
with open(os.path.join(HERE, 'out', 'per_task.jsonl'), 'w', encoding='utf-8') as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
