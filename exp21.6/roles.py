"""exp21.6 - does the ROLE of a word help BM25? One formula (BM25F), the file cut into fields:

  A  text                                   = plain BM25 (checked: the same lists)
  B  text + definitions                     the names the file defines (svitovyd's map)
  C1 text + definitions + callers (names)   the names of the files that call it, and the names they call
  C2 text + definitions + callers (lines)   the very lines of other files where its names are called

BM25F: a word's count in each field is levelled by that field's length, times the field's weight, summed, then the usual
BM25 curve. Main run, fixed before the first look: definitions x3, callers x1, k1 1.2, b 0.75 in every field. Then a grid
of weights - only to see how much they matter, not to choose the best.
sqlfluff (the draft project): exp16.5's tasks x 4 texts, the code before them.   python roles.py -> out/results.txt
"""
import sys, os, json, re, sqlite3, math, collections as C
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__)); sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, 'C:/Projects/svitovyd'); sys.path.insert(1, os.path.join(HERE, '..', 'exp21'))
import svitovyd.indexer as IDX, svitovyd.query as QQ
from svitovyd.graph import _COMMON
from bm25 import BM25, split
D = 'C:/Projects/Data/exp21/sqlfluff/'; CODE = D + 'code/'; norm = lambda f: f.replace('\\', '/')
mp = D + 'map_rules4.txt'
if not os.path.exists(mp): open(mp, 'w', encoding='utf-8').write(IDX.build_map(CODE, 2))
d, l = QQ.parse_map(mp); raw = {norm(f): open(CODE + norm(f), encoding='utf-8', errors='ignore').read() for f in d}
text = {f: f + '\n' + t for f, t in raw.items()}
defs = {norm(f): ' '.join(v) for f, v in d.items()}
names, lines = C.defaultdict(list), C.defaultdict(list)
for a, targets in l.items():
    a = norm(a); called = {norm(b): [n for n, k in r.items() if 'call' in k.split(',')] for b, r in targets.items()}
    want = set().union(*called.values()) if called else set()
    if not want: continue
    hold = C.defaultdict(list)
    for ln in raw[a].splitlines():
        for w in want.intersection(re.findall(r'(\w+)\s*\(', ln)): hold[w].append(ln.strip()[:300])
    for b, ns in called.items():
        if ns: names[b].append(a.rsplit('/', 1)[-1].split('.')[0] + ' ' + ' '.join(ns)); lines[b] += [x for n in ns for x in hold[n]]
FIELDS = {'text': text, 'defs': defs, 'names': {f: '\n'.join(v) for f, v in names.items()}, 'lines': {f: '\n'.join(v) for f, v in lines.items()}}
class BM25F:
    def __init__(s, k1=1.2, b=.75):
        s.k1, s.post, s.N = k1, {}, len(text)
        for name, docs in FIELDS.items():
            c = {f: C.Counter(split(t)) for f, t in docs.items()}; n = {f: sum(x.values()) for f, x in c.items()}
            full = [x for x in n.values() if x]; av = sum(full) / len(full)                  # an empty field is no field: not in the average
            p = s.post[name] = C.defaultdict(dict)
            for f, x in c.items():
                for w, k in x.items(): p[w][f] = k / (1 - b + b * n[f] / av)
    def find(s, q, weights, top=50):
        sc = C.Counter()
        for w in set(split(q)):
            if w in _COMMON: continue
            tf = C.Counter()
            for name, x in weights.items():
                for f, v in s.post[name].get(w, {}).items(): tf[f] += x * v
            idf = math.log(1 + (s.N - len(tf) + .5) / (len(tf) + .5))
            for f, v in tf.items(): sc[f] += idf * v * (s.k1 + 1) / (v + s.k1)
        return sorted(sc, key=lambda f: (-sc[f], f))[:top]
def sign(a, b):
    up = sum(y > x for x, y in zip(a, b)); dn = sum(y < x for x, y in zip(a, b)); n = up + dn
    return f'{up} better / {dn} worse, p={min(1, 2 * sum(comb(n, i) for i in range(min(up, dn) + 1)) / 2 ** n) if n else 1:.3f}'
L = lambda f: [json.loads(x) for x in open(os.path.join(HERE, '..', 'exp16.5', f), encoding='utf-8')]
T = L('tasks.jsonl'); db = sqlite3.connect('file:C:/Projects/Data/sqlfluff.db?mode=ro', uri=True)
tb = 'TASK' if db.execute("select 1 from sqlite_master where name='TASK'").fetchone() else 'TASKS'
desc = {str(n): d or '' for n, d in db.execute(f'select NAME, DESCRIPTION from "{tb}"')}
gold = {str(x['task']): g for x in T if (g := set(x['gold']) & set(text))}
SETS = {'title': {str(x['task']): x['title'] for x in T}, 'title+description': {str(x['task']): x['title'] + '\n' + ' '.join(desc.get(str(x['task']), '').split()[:60]) for x in T},
        'newcomer': {str(x['task']): x['query'] for x in L('tasks_paraphrased.jsonl')}, 'qwen': {str(x['task']): x['query'] for x in L('tasks_qwen.jsonl')}}
F, plain = BM25F(), BM25(text, split)
out = open(os.path.join(HERE, 'out', 'results.txt'), 'w', encoding='utf-8')
def say(x): print(x, flush=True); print(x, file=out, flush=True)
def run(w):
    r = {s: [F.find(Q[t], w, 10) for t in gold] for s, Q in SETS.items()}
    return {s: [[i for i, f in enumerate(x) if f in g] for x, g in zip(v, gold.values())] for s, v in r.items()}
for Q in SETS.values():
    for t in list(gold)[:10]: assert F.find(Q[t], {'text': 1}) == plain.find(Q[t])
cnt = lambda n: f"{sum(1 for x in FIELDS[n].values() if x)} files, {sum(map(len, FIELDS[n].values())) / 1e6:.2f} M characters"
say(f"sqlfluff, {len(gold)} tasks, {len(text)} files. Fields: " + '; '.join(f'{n}: {cnt(n)}' for n in FIELDS)); say('\nhit@10 for ' + ' | '.join(SETS))
A = None
def row(label, w):
    global A
    r = run(w); one = [sum(bool(x) for x in v) for v in zip(*r.values())]; files = [sum(map(len, v)) for v in zip(*r.values())]
    h = [sum(map(bool, v)) for v in r.values()]; mrr = sum(1 / (x[0] + 1) for v in r.values() for x in v if x) / len(gold) / len(r)
    if A is None: A = (one, files, r)
    say(f'{label:44} {h} sum {sum(h)} | gold files {sum(files)} | MRR {mrr:.3f}' + ('' if A[0] is one else f' | against A, tasks: {sign(A[0], one)}; files: {sign(A[1], files)}')); return one, files
say('\n## Main run'); row('A  BM25: text', {'text': 1}); b = row('B  + definitions x3', {'text': 1, 'defs': 3})
for n, x in (('C1 + definitions x3 + callers names x1', 'names'), ('C2 + definitions x3 + callers lines x1', 'lines')):
    c = row(n, {'text': 1, 'defs': 3, x: 1}); say(f'      against B, tasks: {sign(b[0], c[0])}; files: {sign(b[1], c[1])}')
say('\n## Weights (a look, not a choice)')
for x in (1, 3, 10): row(f'definitions x{x}', {'text': 1, 'defs': x})
for n in ('names', 'lines'):
    for x in (.3, 1, 3): row(f'callers {n} x{x}, no definitions', {'text': 1, n: x})
    for x in (.3, 3): row(f'definitions x3 + callers {n} x{x}', {'text': 1, 'defs': 3, n: x})
