"""exp21.2 - the frozen method on Flink and SonarQube (PLAN.md), and the time of each method.

  python validate.py flink | sonar
Writes out/<project>.txt, out/<project>_per_task.jsonl; the map goes to C:/Projects/Data/exp21/<project>/map.txt.
"""
import sys, os, json, re, time, functools, collections
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__)); P = sys.argv[1]
sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, 'C:/Projects/svitovyd'); sys.path.insert(1, os.path.join(HERE, '..', 'exp21'))
CODE = f'C:/Projects/Data/exp20/{P}/repo'; OUT = f'C:/Projects/Data/exp21/{P}/'; E20 = os.path.join(HERE, '..', 'exp20', P) + '/'
os.makedirs(OUT, exist_ok=True)
import indexer_rules3 as IDX          # svitovyd's indexer as it was in this experiment
import svitovyd.graph as G, svitovyd.query as QQ
from fast import Fast, rrf, find_files
from bm25 import BM25, raw, split
LOG = open(os.path.join(HERE, 'out', f'{P}.txt'), 'w', encoding='utf-8')
def say(*a):
    print(*a, flush=True); print(*a, file=LOG, flush=True)
norm = lambda f: f.replace('\\', '/')
def sign(a, b):
    up = sum(y > x for x, y in zip(a, b)); dn = sum(y < x for x, y in zip(a, b)); n = up + dn
    p = min(1, 2 * sum(comb(n, i) for i in range(min(up, dn) + 1)) / 2 ** n) if n else 1
    return f'{up} better / {dn} worse, p={p:.4f}'
L = lambda f: {x['task']: x for x in (json.loads(y) for y in open(E20 + f, encoding='utf-8'))}
T = L('tests.jsonl'); S1, S2 = L('generalized_qwen36.jsonl'), L('generalized_syn_ministral3b.jsonl')
gold = {t: v['gold'] for t, v in json.load(open(E20 + 'gold.json', encoding='utf-8')).items()}
long = lambda x: (x['title'] or '') + '\n' + ' '.join((x['desc'] or '').split()[:60])
SETS = {'title': {t: x['title'] for t, x in T.items()}, 'title+description': {t: long(x) for t, x in T.items()},
        'general (qwen3.6)': {t: long(S1[t]) for t in T}, 'general (ministral3b)': {t: long(S2[t]) for t in T}}
say(f'# exp21 part 2 - {P}\n\n## Time (one process, this laptop, i5-1135G7)')
def timed(label, f):
    t = time.perf_counter(); r = f(); say(f'{label}: {time.perf_counter() - t:.2f} s'); return r
mp = OUT + 'map.txt'
text = timed('svitovyd: build the map', lambda: IDX.build_map(CODE, 2))
open(mp, 'w', encoding='utf-8').write(text); say(f'  map {len(text) / 1e6:.1f} M characters'); del text
idx = timed('svitovyd search: load the map', lambda: G.load(mp))
d, l = timed('svitovyd find: read the map', lambda: QQ.parse_map(mp))
def read_all(): return {norm(f): norm(f) + '\n' + open(os.path.join(CODE, f), encoding='utf-8', errors='ignore').read() for f in d}
full = timed('BM25: read the files', read_all); say(f'  {len(full)} files, {sum(map(len, full.values())) / 1e6:.1f} M characters')
BS = timed('BM25 names split: build the index', lambda: BM25(full, split)); BR = timed('BM25 words as they are: build the index', lambda: BM25(full, raw)); del full
QQ.parse_map = functools.lru_cache(1)(lambda m: (d, l))
F = Fast(mp)
for q in list(SETS['title'].values())[:3]:
    assert [f['file'] for f in find_files(mp, q)['files']] == F.find(q)
G.files_for_text(idx, 'warm up the word index', 5)
for sn in ('title', 'title+description'):
    qs = list(SETS[sn].values())[:20]
    for name, f in (('svitovyd search', lambda q: G.files_for_text(idx, q, 50)), ('svitovyd find (as shipped)', lambda q: find_files(mp, q, 50)),
                    ('svitovyd find (inverted, fast.py)', lambda q: (F.cache.clear(), F.find(q, 50))), ('BM25 names split', lambda q: BS.find(q)), ('BM25 words', lambda q: BR.find(q))):
        t = time.perf_counter()
        for q in qs: f(q)
        say(f'one query, {sn}: {name}: {(time.perf_counter() - t) / len(qs) * 1000:.0f} ms')
have = {norm(f) for f in d}; gold = {t: set(g) & have for t, g in gold.items()}; tasks = [t for t in T if gold[t]]
say(f'\n## Top 10: {len(tasks)} of {len(T)} tasks have a changed file on the map ({len(have)} files)')
NAMES = ['search', 'find', 'dvozir', 'BM25 words', 'BM25 split', 'map + text']; res = {}; rows = []
for sn, Q in SETS.items():
    R = {t: [] for t in NAMES}
    for t in tasks:
        q = Q[t]; a = [norm(f['file']) for f in G.files_for_text(idx, q, 50)['files']]; b = [norm(f) for f in F.find(q, 50)]; c = BS.find(q)
        if len(F.cache) > 800: F.cache.clear()
        r = {'search': a, 'find': b, 'dvozir': rrf(a, b), 'BM25 words': BR.find(q), 'BM25 split': c, 'map + text': rrf(a, b, c)}
        for m in NAMES: R[m].append([i for i, f in enumerate(r[m][:10]) if f in gold[t]])
        rows.append({'task': t, 'set': sn, 'gold': sorted(gold[t]), **{m: r[m][:10] for m in NAMES}})
    for m, v in R.items():
        n = len(v); res[sn, m] = [len(k) for k in v]
        say(f"{sn:21} | {m:10} | hit@1 {sum(0 in k for k in v):3} | hit@10 {sum(bool(k) for k in v):3} | gold files {sum(map(len, v)):4} | MRR {sum(1 / (k[0] + 1) for k in v if k) / n:.3f}")
hit = lambda s, m: sum(map(bool, res[s, m])); one = lambda s, m: [int(bool(x)) for x in res[s, m]]
Z = lambda m: [sum(v) for v in zip(*[one(s, m) for s in SETS])]
say('\n## hit@10 over the texts'); base = NAMES[:-1]
for m in NAMES: say(f"{m:10} {[hit(s, m) for s in SETS]} sum {sum(hit(s, m) for s in SETS)} | behind the best single {[hit(s, m) - max(hit(s, u) for u in base) for s in SETS]}")
say('\n## MAIN: BM25 split -> map + text, one value per task:', sign(Z('BM25 split'), Z('map + text')))
for a, b in (('BM25 split', 'map + text'), ('BM25 split', 'dvozir'), ('dvozir', 'map + text'), ('search', 'dvozir'), ('find', 'dvozir')):
    if a + b != 'BM25 splitmap + text': say(f'{a} -> {b} | one value per task: {sign(Z(a), Z(b))}')
    for s in SETS: say(f'   {a} -> {b} | {s} | found or not {sign(one(s, a), one(s, b))} | gold files {sign(res[s, a], res[s, b])}')
with open(os.path.join(HERE, 'out', f'{P}_per_task.jsonl'), 'w', encoding='utf-8') as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
