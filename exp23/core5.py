"""exp23 - the core read straight from the map of rules 5, nothing filtered here: foundation = used by the most files, assembly = uses the most, used by <= 2.
  python core5.py sqlfluff | sonar | flink    -> out/<p>_core5.txt"""
import sys, os, re, io, contextlib
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); P = sys.argv[1]
exec(open(os.path.join(HERE, 'core.py'), encoding='utf-8').read().split("\nout = open(")[0].replace('map20_rules4.txt', 'map20_rules5.txt'))
E = {n(a): {n(b): r for b, r in v.items() if n(b) in F and n(b) != n(a)} for a, v in l.items() if n(a) in F}; ind = Counter(b for v in E.values() for b in v); why = {}
for v in E.values():
    for b, r in v.items(): why.setdefault(b, Counter()).update(list(r))
out = open(os.path.join(HERE, 'out', P + '_core5.txt'), 'w', encoding='utf-8')
def say(x=''): print(x); print(x, file=out)
say(f'{P}: {len(F)} program files without tests, {sum(map(len, E.values()))} linked pairs'); c = 0; o = sorted(F, key=lambda x: (-ind[x], x)); say('## the foundation')
for i, x in enumerate(o[:25], 1): c += size[x]; say(f"{i:2} {x[-95:]:95} {ind[x]:4} | sum {c:6} | {', '.join(f'{w} {k}' for w, k in why[x].most_common(4))}")
s = set(o[:20]); say(f'   first 20: {sum(size[x] for x in s)} characters; {sum(bool(s & E.get(a, {}).keys()) for a in F - s)}/{len(F - s)} other files use it directly'); say('## the assembly (used by <= 2)')
for x in sorted((x for x in F if ind[x] <= 2), key=lambda x: (-len(E.get(x, {})), x))[:12]: say(f'   {x[-95:]:95} uses {len(E.get(x, {})):4}')
