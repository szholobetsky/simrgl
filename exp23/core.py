"""exp23 - the core of a project found by svitovyd's map: what to read first when the whole compact record is too long (the author's idea).
  python core.py sqlfluff | sonar | flink     -> out/<p>.txt
Program files without tests. Foundation = PageRank over the links (a link's weight = the root of the number of names);
assembly = files that themselves use the most other files while hardly anyone uses them (<= 2).
'plain' = every name links; 'compound' = only names of two or more parts (rule_context, not result);
'types' (added after the first look) = only names written like a type (BaseSegment), ordered by how many files use the file, not by PageRank."""
import sys, os, re, time
from collections import defaultdict, Counter
sys.path.insert(0, 'C:/Projects/svitovyd'); sys.stdout.reconfigure(encoding='utf-8')
import svitovyd.query as Q
P = sys.argv[1]; D = f'C:/Projects/Data/exp21/{P}/'; HERE = os.path.dirname(os.path.abspath(__file__)); t0 = time.time()
CODE = ('.py', '.java', '.ts', '.tsx', '.js', '.jsx', '.scala', '.rs', '.kt', '.go', '.c', '.h', '.cpp', '.cs')
TEST = re.compile(r'(^|/)(tests?|testing|__tests__|it|testfixtures|fixtures|__mocks__|mocks|examples?|[\w-]*-tests?|[\w-]*-testing|[\w-]*-examples?|[\w-]*test-utils?)(/|$)|(Test|Tests|ITCase|TestBase|-test|_test|\.test)\.\w+$', re.I)
n = lambda f: f.replace('\\', '/'); SN = re.compile(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|_')
compound = lambda w: len([x for x in SN.split(w) if x]) > 1
d, l = Q.parse_map(D + 'map20_rules4.txt'); every = {n(x) for x in d}; F = {x for x in every if x.endswith(CODE) and not TEST.search(x)}
size = defaultdict(int); text = defaultdict(list); f = None
for x in open(D + 'compact.txt', encoding='utf-8'):
    if x.startswith('#'): continue
    if not x.strip(): f = None; continue
    if f is None: f = n(x.strip())
    size[f] += len(x); text[f].append(x)
out = open(os.path.join(HERE, 'out', P + '.txt'), 'w', encoding='utf-8')
def say(x=''): print(x, flush=True); print(x, file=out, flush=True)
def rank(E, rev=False):
    pr = dict.fromkeys(F, 1 / len(F)); tot = {a: sum(v.values()) for a, v in E.items()}
    for _ in range(40):
        new = dict.fromkeys(F, .15 / len(F)); lost = 0
        for a, v in pr.items():
            if not tot.get(a): lost += v; continue
            for b, k in E[a].items(): new[b] += .85 * v * k / tot[a]
        pr = {x: v + .85 * lost / len(F) for x, v in new.items()}
    return sorted(F, key=lambda x: -pr[x])
say(f'{P}: {len(every)} files on the map, {len(F)} program files without tests; compact: all {sum(size[x] for x in every)}, these {sum(size[x] for x in F)} characters')
CORE = {}
like_type = lambda w: w[:1].isupper() and not w.isupper() and '_' not in w and compound(w)
KEEP = {'plain': lambda w: True, 'compound': compound, 'types': like_type}
for way in KEEP:
    E = {}
    for a, v in l.items():
        a = n(a)
        if a in F: E[a] = {n(b): sum(map(KEEP[way], r)) ** .5 for b, r in v.items() if n(b) in F and n(b) != a}; E[a] = {b: k for b, k in E[a].items() if k}
    ind = Counter(b for v in E.values() for b in v); o = sorted(F, key=lambda x: (-ind[x], x)) if way == 'types' else rank(E); CORE[way] = o
    say(f'\n## {way}: the foundation'); c = 0
    for i, x in enumerate(o[:25], 1): c += size[x]; say(f'{i:2} {x[-105:]:105} used by {ind[x]:4} | {size[x]:6} | sum {c}')
    for k in (20, 50, 100):
        s = set(o[:k]); r = F - s; say(f'   first {k}: {sum(size[x] for x in s)} characters; {sum(bool(s & E.get(a, {}).keys()) for a in r)}/{len(r)} other files use it directly')
    s = sorted((x for x in F if ind[x] <= 2), key=lambda x: -len(E.get(x, {})))
    say(f'## {way}: the assembly (used by <= 2)')
    for x in s[:15]: say(f'   {x[-105:]:105} uses {len(E.get(x, {})):4} | used by {ind[x]} | {size[x]}')
    w = Counter(q for a, v in l.items() if n(a) in F for b, r in v.items() if n(b) in o[:20] for q in r); say('   names that link most to the first 20: ' + ', '.join(f'{q} {k}' for q, k in w.most_common(25)))
say(f'\nplain and compound: {len(set(CORE["plain"][:20]) & set(CORE["compound"][:20]))} of the first 20 in common; {time.time() - t0:.0f} s')
