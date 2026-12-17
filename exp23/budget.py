"""exp23 - the core within a budget of tokens: three ways to spend it, half on the foundation, half on the assembly.
  full  = whole compact blocks, the top files until the half is full
  names = only the path and the classes of each file, as many files as fit
  mixed = path + only the names other files really take from it (foundation) or it takes from others (assembly); the next thing
          written is always the one that explains the most links per character
  python budget.py sqlfluff | sonar | flink [tokens]   -> out/<p>_budget_<way>.txt"""
import sys, os, re, io, heapq
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); P = sys.argv[1]; LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
exec(open(os.path.join(HERE, 'core.py'), encoding='utf-8').read().split("\nout = open(")[0].replace('map20_rules4.txt', 'map20_rules5.txt'))
PER = 3.0                                                       # characters in a token of such a text, see the check with a model
half = LIMIT * PER / 2
E = {n(a): {n(b): set(r) for b, r in v.items() if n(b) in F and n(b) != n(a)} for a, v in l.items() if n(a) in F}
users = defaultdict(lambda: defaultdict(set)); ind = Counter()   # file -> name -> who uses it
for a, v in E.items():
    for b, r in v.items():
        ind[b] += 1
        for w in r: users[b][w].add(a)
takes = {a: {w: {b for b in v if w in v[b]} for w in set().union(*v.values())} if v else {} for a, v in E.items()}
found = sorted(F, key=lambda x: (-ind[x], x)); asm = sorted((x for x in F if ind[x] <= 2), key=lambda x: (-len(E.get(x, {})), x))
def top_classes(f): return [re.match(r'([^\s:]+):\d+', x).group(1) for x in text[f] if re.match(r'[^\s:]+:\d+', x)]
def full(order):
    out, c, shown = [], 0, []
    for f in order:
        b = f + '\n' + ''.join(text[f])
        if c + len(b) > half: break
        out.append(b); c += len(b) + 1; shown.append(f)
    return '\n'.join(out), {f: None for f in shown}
def names(order):
    out, c, shown = [], 0, {}
    for f in order:
        b = f + ': ' + ', '.join(top_classes(f)[:8])
        if c + len(b) > half: break
        out.append(b); c += len(b) + 1; shown[f] = None
    return '\n'.join(out), shown
def mixed(side):
    src = users if side == 'f' else {a: takes[a] for a in asm if a in takes}
    chosen = {}; left = half; seen = set()                       # seen: files already explained, they count once
    while True:
        best = None
        for f in (found[:300] if side == 'f' else asm[:300]):
            if f not in src: continue
            have = chosen.get(f); opened = have is not None
            cand = [(w, u - seen if side == 'f' else u) for w, u in src[f].items() if not opened or w not in have]
            if not cand: continue
            if opened:
                w, u = max(cand, key=lambda x: (len(x[1]) / (len(x[0]) + 2), x[0])); cost = len(w) + 2; gain = len(u); pick = [w]
            else:
                cand.sort(key=lambda x: -len(x[1])); pick = [w for w, _ in cand[:4]]; cost = len(f) + 2 + sum(len(w) + 2 for w in pick); gain = len(set().union(*(u for _, u in cand[:4])))
            if cost <= left and gain and (best is None or gain / cost > best[0]): best = (gain / cost, f, pick, cost)
        if not best: break
        _, f, pick, cost = best; chosen.setdefault(f, []).extend(pick); left -= cost
        if side == 'f':
            for w in pick: seen |= users[f][w]
    return '\n'.join(f'{f}: {", ".join(w)}' for f, w in chosen.items()), chosen
for way in ('full', 'names', 'mixed'):
    (a, A), (b, B) = (full(found), full(asm)) if way == 'full' else (names(found), names(asm)) if way == 'names' else (mixed('f'), mixed('a'))
    t = '# used by many\n' + a + '\n\n# uses many: where things are put together\n' + b + '\n'
    open(os.path.join(HERE, 'out', f'{P}_budget_{way}.txt'), 'w', encoding='utf-8').write(t)
    ex = {x for f in A for w in (users[f] if A[f] is None else A[f]) for x in users[f][w]}; to = {x for f in B for x in E.get(f, {})}
    print(f'{P} {way:5} | {len(t):6} characters | foundation {len(A):3} files, used by {len(ex):4} of {len(F)} ({len(ex) / len(F):.0%}) | assembly {len(B):3} files, they use {len(to):4} ({len(to) / len(F):.0%})')
