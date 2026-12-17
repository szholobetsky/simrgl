"""exp22.1, the author's question: the exact folder missed - but does the proposal look the right way? (a look after the run) -> out/near.txt
For a created file: E = the nearest folder above it that existed. Best of the proposed folders (at most 2):
  exact     the file's own folder
  beside    inside E, or inside the parent of the file's folder (dialects/mysql proposed for dialects/mariadb)
  module    the same module = the path up to src / test / tests (or the first two parts when there is none)
  share     how small the common folder is: files under it / files of the project (median; small = near)
Against: 'always the same' - the two folders where the past created most often (the rules' own commonest targets)."""
import sys, os, json, posixpath
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, 'C:/Projects/boyan'); sys.path.insert(0, os.path.join(HERE, '..', 'exp21.7'))
from tune import sign
from boyan.gaps import SEP
from boyan.search import open_index
out = open(os.path.join(HERE, 'out', 'near.txt'), 'w', encoding='utf-8')
def say(x): print(x); print(x, file=out)
up = posixpath.dirname; inside = lambda d, a: a != '' and (d == a or d.startswith(a + '/'))
def module(d):
    q = d.split('/')
    for i, x in enumerate(q):
        if x in ('src', 'test', 'tests') and i: return '/'.join(q[:i])
    return '/'.join(q[:2])
def common(a, b):
    r = []
    for x, y in zip(a.split('/'), b.split('/')):
        if x != y: break
        r.append(x)
    return '/'.join(r)
R = [json.loads(x) for x in open(os.path.join(HERE, 'out', 'rows.jsonl'), encoding='utf-8')]
for p in ('sqlfluff', 'sonar', 'flink'):
    root = f'C:/Projects/Data/exp20/{p}/repo'; under = Counter(); total = 0
    for d, ds, fs in os.walk(root):
        ds[:] = [x for x in ds if not x.startswith('.')]; rel = os.path.relpath(d, root).replace('\\', '/'); rel = '' if rel == '.' else rel; total += len(fs); a = rel
        while True:
            under[a] += len(fs)
            if not a: break
            a = up(a)
    rules = open_index(f'C:/Projects/Data/exp20/{p}/boyan').gap_rules; C = Counter()
    for v in rules.values():
        for s in {s.split(SEP)[0] for s in v}: C[s] += 1
    same = [d for d, _ in C.most_common(2)]; say(f'\n### {p}; always the same: {same}; modules: {len({module(d) for d in under if d})}')
    for s in dict.fromkeys(r['set'] for r in R if r['project'] == p):
        K = {}
        for r in R:
            if r['project'] != p or r['set'] != s or r['anchors'] != 'magura' or not r['created']: continue
            for who, F in (('proposed', [x[0] for x in r['proposed']]), ('always the same', same)):
                c = K.setdefault(who, {'n': 0, 'exact': 0, 'beside': 0, 'module': 0, 'share': [], 't_beside': [], 't_module': []}); b = m = 0
                for f in r['created']:
                    d = E = up(f); c['n'] += 1
                    while E and E not in under: E = up(E)
                    x = d in F; y = x or any(inside(g, E) or inside(g, up(d)) for g in F); z = any(module(g) == module(d) for g in F); c['exact'] += x; c['beside'] += y; c['module'] += z; b += y; m += z
                    c['share'].append(min((under[common(g, d)] / total for g in F), default=1))
                c['t_beside'].append(b / len(r['created'])); c['t_module'].append(m / len(r['created']))
        for who, c in K.items():
            n = c['n']; q = sorted(c['share']); t = len(c['t_module']); say(f"{s[:22]:22} {who:16} files {n}: exact {c['exact'] / n:.0%}, beside {c['beside'] / n:.0%}, module {c['module'] / n:.0%}, common folder holds {q[n // 2]:.1%} of the project | per task, mean: beside {sum(c['t_beside']) / t:.0%}, module {sum(c['t_module']) / t:.0%}")
        say(f"{'':22} always the same -> proposed, module, per task: {sign(K['always the same']['t_module'], K['proposed']['t_module'])}; beside: {sign(K['always the same']['t_beside'], K['proposed']['t_beside'])}")
