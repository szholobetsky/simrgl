"""exp21.7 - BM25F that tunes its weights on the project's own older tasks, checked on the newer ones (PLAN.md).

  python tune.py                 all three projects -> out/results.txt, out/scores.json
  python tune.py --tune-only P   only the older tasks of one project (a check of the script; the newer ones are not read)
"""
import sys, os, json, re, math, itertools, collections as C
from math import comb
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, 'C:/Projects/svitovyd'); sys.path.insert(1, os.path.join(HERE, '..', 'exp21'))
import svitovyd.indexer as IDX, svitovyd.query as QQ
from svitovyd.graph import _COMMON
from bm25 import split
K1 = 1.2; TEXTS = ('title', 'title+description')
GRID = [dict(path=p, defs=d, lines=c, b=b) for p, d, c, b in itertools.product((0, 3, 10, 30), (0, 3, 10, 30), (0, .3), (.75, .4, .2))]
PLAIN = 0; assert GRID[PLAIN] == dict(path=0, defs=0, lines=0, b=.75)
norm = lambda f: f.replace('\\', '/')
first60 = lambda x: (x['title'] or '') + '\n' + ' '.join((x['desc'] or '').split()[:60])

class Project:
    def __init__(s, p, newer=True, queries=None):          # queries: {name: {task: text}} in place of the tasks' own (exp21.8)
        E = os.path.join(HERE, '..', 'exp20', p) + '/'; code = f'C:/Projects/Data/exp20/{p}/repo/'; s.p = p
        J = lambda f: [json.loads(x) for x in open(E + f, encoding='utf-8')]
        T = sorted(J('tests.jsonl'), key=lambda x: (x['first'], x['task'])); part = {x['task']: ('older' if i < 100 else 'newer') for i, x in enumerate(T)}
        if not newer: T = T[:100]
        Q = {'title': {x['task']: x['title'] for x in T}, 'title+description': {x['task']: first60(x) for x in T}}
        if newer and os.path.exists(E + 'generalized_qwen36.jsonl'):
            for n, f in (('general (qwen3.6)', 'generalized_qwen36'), ('general (ministral3b)', 'generalized_syn_ministral3b')):
                Q[n] = {x['task']: first60(x) for x in J(f + '.jsonl') if part[x['task']] == 'newer'}
        if queries is not None: Q = queries
        mp = f'C:/Projects/Data/exp21/{p}/map20_rules4.txt'; os.makedirs(os.path.dirname(mp), exist_ok=True)
        if not os.path.exists(mp):
            t = IDX.build_map(code, 2); open(mp, 'w', encoding='utf-8').write(t); del t
        d, l = QQ.parse_map(mp); s.files = [norm(f) for f in d]; at = {f: i for i, f in enumerate(s.files)}; n = len(s.files)
        gold = json.load(open(E + 'gold.json', encoding='utf-8'))
        s.gold = {x['task']: g for x in T if (g := {at[f] for f in gold[x['task']]['exists'] if f in at})}
        s.part = {t: part[t] for t in s.gold}; s.words = {k: {t: [w for w in set(split(q)) if w not in _COMMON] for t, q in v.items() if t in s.gold} for k, v in Q.items()}
        vocab = {w for v in s.words.values() for ws in v.values() for w in ws}                # only words somebody asks for are kept: little memory
        F = ('text', 'path', 'defs', 'lines'); tf = {f: C.defaultdict(C.Counter) for f in F}; s.len = {f: np.zeros(n) for f in F}
        def add(field, i, text):
            c = C.Counter(split(text)); s.len[field][i] += sum(c.values())
            for w in vocab.intersection(c): tf[field][w][i] += c[w]
        for f, v in d.items():
            i = at[norm(f)]; body = open(code + norm(f), encoding='utf-8', errors='ignore').read()
            add('text', i, norm(f) + '\n' + body); add('path', i, norm(f)); add('defs', i, ' '.join(v))
            called = {at[norm(b)]: ns for b, r in l.get(f, {}).items() if norm(b) in at and (ns := [x for x, k in r.items() if 'call' in k.split(',')])}
            want = {x for ns in called.values() for x in ns}; hold = C.defaultdict(list)
            if not want: continue
            for ln in body.splitlines():
                for w in want.intersection(re.findall(r'(\w+)\s*\(', ln)): hold[w].append(ln.strip()[:300])
            for b, ns in called.items(): add('lines', b, '\n'.join(x for y in ns for x in hold[y]))
        s.tf = {f: {w: (np.fromiter(c, int), np.fromiter(c.values(), float)) for w, c in v.items()} for f, v in tf.items()}
        s.av = {f: (x[x > 0].mean() if (x > 0).any() else 1) for f, x in s.len.items()}
    def rank(s, words, g, top=100):
        n = len(s.files); sc = np.zeros(n); W = [('text', 1)] + [(f, g[f]) for f in ('path', 'defs', 'lines') if g[f]]
        for w in words:
            x = np.zeros(n)
            for f, k in W:
                if w in s.tf[f]:
                    i, c = s.tf[f][w]; x[i] += k * c / (1 - g['b'] + g['b'] * s.len[f][i] / s.av[f])
            m = int((x > 0).sum())
            if m: sc += math.log(1 + (n - m + .5) / (m + .5)) * x * (K1 + 1) / (x + K1)
        r = np.argsort(-sc, kind='stable')[:top]; return [int(i) for i in r if sc[i] > 0]
    def score(s, text, part):
        """variant -> {task: (AP over the first 100, rank of the first right file or 0, right files in the top 10)}"""
        out = []
        for g in GRID:
            o = {}
            for t, ws in s.words[text].items():
                if s.part[t] != part: continue
                hits = [i + 1 for i, f in enumerate(s.rank(ws, g)) if f in s.gold[t]]
                o[t] = (sum((k + 1) / r for k, r in enumerate(hits)) / min(100, len(s.gold[t])), hits[0] if hits else 0, sum(r <= 10 for r in hits))
            out.append(o)
        return out
def sign(a, b):
    up = sum(y > x + 1e-12 for x, y in zip(a, b)); dn = sum(y < x - 1e-12 for x, y in zip(a, b)); n = up + dn
    return f'{up} better / {dn} worse, p={min(1, 2 * sum(comb(n, i) for i in range(min(up, dn) + 1)) / 2 ** n) if n else 1:.4f}'
show = lambda g: f"path {g['path']}, definitions {g['defs']}, callers {g['lines']}, b {g['b']}"
def ap(S, v):                                          # one number per task: AP, mean of the two texts; the tasks in time order
    return [sum(S[t][v][k][0] for t in TEXTS) / 2 for k in S['title'][v]]
def choose(S):
    A = [ap(S, v) for v in range(len(GRID))]; h = len(A[0]) // 2; m = np.mean
    ok = [v for v in range(len(GRID)) if v != PLAIN and m(A[v][:h]) > m(A[PLAIN][:h]) and m(A[v][h:]) > m(A[PLAIN][h:])]
    return max(ok, key=lambda v: (m(A[v]), -v)) if ok else PLAIN
if __name__ == '__main__':
    only = sys.argv[2] if sys.argv[1:2] == ['--tune-only'] else None; P = [only] if only else ['sqlfluff', 'sonar', 'flink']; old, new = {}, {}
    out = open(os.path.join(HERE, 'out', 'check.txt' if only else 'results.txt'), 'w', encoding='utf-8')
    def say(x): print(x, flush=True); print(x, file=out, flush=True)
    for p in P:
        X = Project(p, newer=not only); old[p] = {t: X.score(t, 'older') for t in TEXTS}
        if not only: new[p] = {t: X.score(t, 'newer') for t in X.words}
        say(f"## {p}: {len(X.files)} files, tasks with a file on the map: older {sum(v == 'older' for v in X.part.values())}, newer {sum(v == 'newer' for v in X.part.values())}")
        v = choose(old[p]); a = [float(np.mean(ap(old[p], i))) for i in range(len(GRID))]
        for i in sorted(range(len(GRID)), key=lambda i: -a[i]): say(f"   older tasks, AP {a[i]:.4f}  {show(GRID[i])}{'   <- chosen' if i == v else ''}{'   <- plain BM25' if i == PLAIN else ''}")
        del X
    if only: sys.exit()
    json.dump({'grid': GRID, 'older': old, 'newer': new}, open(os.path.join(HERE, 'out', 'scores.json'), 'w'))
    own = {p: choose(old[p]) for p in P}
    foreign = {p: max(range(len(GRID)), key=lambda v: np.mean([np.mean(ap(old[q], v)) / np.mean(ap(old[q], PLAIN)) for q in P if q != p])) for p in P}
    say('\n## The newer tasks'); pool = {k: [] for k in ('plain', 'own', 'foreign')}
    for p in P:
        best = max(range(len(GRID)), key=lambda v: np.mean(ap(new[p], v))); say(f'\n### {p}')
        for label, v in (('plain', PLAIN), ('own', own[p]), ('foreign', foreign[p]), ('ceiling', best)):
            A = ap(new[p], v); R = [f"{sum(0 < x[1] <= 10 for x in S[v].values())}" for S in new[p].values()]
            if label in pool: pool[label] += A
            f = sum(x[2] for t in TEXTS for x in new[p][t][v].values()); mrr = np.mean([1 / x[1] if x[1] else 0 for t in TEXTS for x in new[p][t][v].values()])
            say(f"{label:8} AP {np.mean(A):.4f} | MRR {mrr:.3f} | hit@10 of {len(A)}: {' · '.join(R)} | right files {f} | {show(GRID[v])}" + ('' if label == 'plain' else f" | against plain: {sign(ap(new[p], PLAIN), A)}"))
        say(f"own against foreign: {sign(ap(new[p], foreign[p]), ap(new[p], own[p]))}")
        for t in list(new[p])[2:]: say(f"   {t}: own against plain, AP {sign([x[0] for x in new[p][t][PLAIN].values()], [x[0] for x in new[p][t][own[p]].values()])}")
    say(f"\n## 1. All projects, own weights against plain BM25: {sign(pool['plain'], pool['own'])}\n## 2. All projects, own weights against foreign: {sign(pool['foreign'], pool['own'])}")
