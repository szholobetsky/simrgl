"""exp23 - the core within a budget of tokens: a fixed number of names per file, files under their folder, half on the foundation, half on the assembly.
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

def tree(items):
    """Files under their folder, the folder written once; a class named as its file is not repeated."""
    by = defaultdict(list)
    for f, note in items: by[f.rpartition('/')[0]].append((f.rpartition('/')[2], note))
    return '\n'.join(d + '/\n' + '\n'.join('  ' + x + (' ' + y if y else '') for x, y in v) for d, v in by.items())
stem = lambda f: f.rpartition('/')[2].split('.')[0]
def found_rows(chars, k):
    """Files in the order of how many NEW files each explains; of each the k names most used."""
    seen, out, A = set(), [], {}; pool = set(found[:400])
    while pool:
        f = max(pool, key=lambda x: (len(set().union(*users[x].values()) - seen) if x in users else 0, x)); pool.discard(f)
        if f not in users: break
        new = set().union(*users[f].values()) - seen
        if not new: break
        w = [x for x in sorted(users[f], key=lambda x: (-len(users[f][x]), x)) if x != stem(f)][:k]
        t = tree(out + [(f, f"<-{ind[f]}" + (': ' + ', '.join(w) if w else ''))])
        if len(t) > chars: break
        out.append((f, f"<-{ind[f]}" + (': ' + ', '.join(w) if w else ''))); A[f] = w + [stem(f)] * (stem(f) in users[f]); seen |= new
    return tree(out), A
def asm_rows(chars, k):
    out, B, seen = [], {}, set(); pool = asm[:400]
    while pool:
        f = max(pool, key=lambda x: (len(E[x].keys() - seen) if x in E else 0, x)); pool.remove(f)
        if not E.get(f) or len(E[f].keys() - seen) < 3: break
        w = sorted(takes[f], key=lambda x: (ind[min(takes[f][x])], x))[:0] or [x for x in re.findall(r'[A-Za-z_]\w*', ' '.join(sorted(takes[f]))) if x[:1].isupper()][:k] or sorted(takes[f])[:k]
        row = (f, f"->{len(E[f])}: " + ', '.join(w)); t = tree(out + [row])
        if len(t) > chars: break
        out.append(row); B[f] = w; seen |= E[f].keys()
    return tree(out), B
for k in (0, 2, 4, 8, 16):
    (a, A), (b, B) = found_rows(half, k), asm_rows(half, k or 1)
    t = '# used by many (<- by how many files)\n' + a + '\n\n# put together here (-> how many files it uses)\n' + b + '\n'
    open(os.path.join(HERE, 'out', f'{P}_budget_k{k}.txt'), 'w', encoding='utf-8').write(t)
    ex = {x for f in A for w in A[f] if w in users[f] for x in users[f][w]}; anyn = {x for f in A for w in users[f] for x in users[f][w]}; to = {x for f in B for x in E[f]}
    print(f'{P:8} names per file {k:2} | {len(t):6} characters | foundation {len(A):3} files, used by {len(anyn) / len(F):.0%}, through the names shown {len(ex) / len(F):.0%} | assembly {len(B):3} files, they use {len(to) / len(F):.0%}')
