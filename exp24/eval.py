"""exp24 - count it (PLAN.md).  python eval.py -> out/results.txt"""
import os, re, sys, json, glob, math
from math import comb
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = ['x']; exec(open(os.path.join(HERE, 'run.py'), encoding='utf-8').read().split("if __name__")[0])
LOG = open(os.path.join(HERE, 'out', 'results.txt'), 'w', encoding='utf-8')
def say(*a): print(*a); print(*a, file=LOG)
def sign(a, b):
    up = sum(y > x for x, y in zip(a, b)); dn = sum(y < x for x, y in zip(a, b)); n = up + dn
    return f'{up} / {dn}, p={min(1, 2 * sum(comb(n, i) for i in range(min(up, dn) + 1)) / 2 ** n) if n else 1:.3f}'
ALL = set(FILES); base = Counter(f.rsplit('/', 1)[1] for f in FILES)
def paths(t):
    """The files a text names, in order: exact paths; a wrong path with a real unique name (moved); names of nothing (invented)."""
    good, moved, bad = [], [], []
    for w in re.findall(r'[\w./-]+\.(?:py|cfg|md|toml|pyi|txt|typed|json|yml|yaml)\b|[\w./-]*AGENTS\.md', t.replace('\\', '/')):
        w = w.lstrip('./'); f = w if w in ALL else next((x for x in (f'{ROOT}/{w}', f'src/{w}') if x in ALL), None)
        if f: good.append(f)
        elif base[w.rsplit('/', 1)[-1]] == 1: moved.append(next(x for x in FILES if x.endswith('/' + w.rsplit('/', 1)[-1])))
        else: bad.append(w)
    u = lambda v: list(dict.fromkeys(v)); return u(good), u(moved), u(bad)
parts = lambda s: [p.lower() for w in re.findall(r'[A-Za-z0-9]+', s) for p in {w, *re.findall(r'[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+', w)} if len(p) > 1]
DOC = {f: Counter(parts(f[len(ROOT):])) for f in FILES}; df = Counter(w for d in DOC.values() for w in d); mean = sum(sum(d.values()) for d in DOC.values()) / len(DOC)
def words(text, k):
    q = set(parts(text)); sc = lambda f: sum(math.log(1 + (len(FILES) - df[w] + .5) / (df[w] + .5)) * DOC[f][w] * 2.2 / (DOC[f][w] + 1.2 * (.25 + .75 * sum(DOC[f].values()) / mean)) for w in q if w in DOC[f])
    return sorted(FILES, key=lambda f: (-sc(f), f))[:k]
cut = paths('')[0]; lines = TREE[:2000].count('\n'); shown = []
stack = {}
for l in TREE.split('\n')[1:lines + 1]:
    m = re.match(r'([│ ]*)[├└]── (.*)', l); d = len(m.group(1)) // 4; stack[d] = m.group(2).rstrip('/')
    if not m.group(2).endswith('/'): shown.append('/'.join([ROOT] + [stack[i] for i in range(d + 1)]))
T = {x['task']: x for x in runs()}; dialect = {t for t, x in T.items() if x['dialect']}; new = {t for t in T if t.endswith('n')}
say(f'{len(T)} texts of {len(T) // 2} tasks, {len(dialect)} of them change a dialect file; tree {len(TREE)} characters, {len(FILES)} files; the first 2000 characters hold {len(shown)} files: a needed one in {sum(bool(set(x["gold"]) & set(shown)) for x in T.values())} tasks')
say(f'words of the task alone, top 5: {sum(bool(set(x["gold"]) & set(words(x["text"], 5))) for x in T.values())}; top 10: {sum(bool(set(x["gold"]) & set(words(x["text"], 10))) for x in T.values())}')
say('\nmodel | tasks | a needed file kept: all / dialect / other / other in newcomer words | gold files kept | files kept (median) | copy of the tree | invented lines | moved | words, as many files | model against words'); P = {}
order = lambda f: os.path.getsize(f)
for fn in sorted(glob.glob(os.path.join(HERE, 'out', '*.jsonl'))):
    if os.path.basename(fn).startswith('dev_'): continue
    R = [json.loads(l) for l in open(fn, encoding='utf-8')]; R = list({x['task']: x for x in reversed(R) if x['task'] in T}.values())[::-1]; name = os.path.basename(fn)[:-6]; k1, k2, ks, n, inv, mov, full = [], [], [], [], 0, 0, 0; D, S = {}, {}
    if not R: continue
    for x in R:
        g = set(x['gold']); a, m, b = paths(x['rewrite']['text']); keep = a + [f for f in m if f not in a]; inv += len(b); mov += len(m); full += len(a) + len(b) + len(m)
        k1.append(len(g & set(keep))); k2.append(len(g & set(words(x['text'], len(keep))))); n.append(len(keep)); ks.append(len(x['rewrite']['text']) / len(TREE))
        for q, o in (('direct', D), ('second', S)): a, m, b = paths(x[q]['text']); o[x['task']] = len(g & set((a + m)[:5]))
    P[name] = (D, S, {x['task']: x for x in R}); N = len(R); di = [i for i, x in enumerate(R) if x['task'] in dialect]; ot = [i for i in range(N) if i not in di]; med = lambda v: sorted(v)[len(v) // 2]
    hit = lambda v, ix: f'{sum(v[i] > 0 for i in ix)}/{len(ix)}'
    say(f"{name} | {N} | {hit(k1, range(N))} ({sum(v > 0 for v in k1) / N:.0%}) / {hit(k1, di)} / {hit(k1, ot)} / {hit(k1, [i for i in ot if R[i]['task'] in new])} | {sum(k1)}/{sum(len(x['gold']) for x in R)} | {med(n)} | {med(ks):.0%} | {inv / max(1, full):.0%} | {mov / max(1, full):.0%} | {hit(k2, range(N))}, of them newcomer other {hit(k2, [i for i in ot if R[i]['task'] in new])} | {sign([v > 0 for v in k2], [v > 0 for v in k1])}")
say('\nmodel | direct: a needed file in 5 | second (two steps) | second against direct | other tasks only | seconds: read the tree, write the copy, answer from it')
for name, (D, S, X) in P.items():
    t = list(D); o = [x for x in t if x not in dialect]; h = lambda d, v: [d[x] > 0 for x in v]; av = lambda f: sum(map(f, X.values())) / len(X)
    say(f"{name} | {sum(h(D, t))}/{len(t)} | {sum(h(S, t))} | {sign(h(D, t), h(S, t))} | {sum(h(D, o))} -> {sum(h(S, o))} of {len(o)} | {av(lambda x: x['direct']['read_s']):.0f}, {av(lambda x: x['rewrite']['write_s']):.0f}, {av(lambda x: x['second']['total_s']):.0f}")
small = [m for m in P if not re.search('35b|20b|26b|30b|24b', m)]
for label, ms in (('small models', small), ('all models', list(P))):
    t = [x for x in T if all(x in P[m][0] for m in ms)]
    if t: say(f"{label} together, one value a task ({len(t)} tasks, {len(ms)} models): {sum(P[m][0][x] > 0 for m in ms for x in t)} -> {sum(P[m][1][x] > 0 for m in ms for x in t)} | {sign([sum(P[m][0][x] > 0 for m in ms) for x in t], [sum(P[m][1][x] > 0 for m in ms) for x in t])}")
