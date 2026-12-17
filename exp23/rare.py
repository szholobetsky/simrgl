"""exp23 - the author: a name used almost everywhere is no link, even a true one (flink, java, DbSession alike). Nothing tuned: the rule of the
compact record as it is - a name used in more than 2 % of the files (and more than 10) links nothing -, every other name counts. Then look.
  python rare.py sqlfluff | sonar | flink     -> out/<p>_rare.txt"""
import sys, os, re, io, contextlib, json
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); P = sys.argv[1]
with contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO(), encoding='utf-8')):
    exec(open(os.path.join(HERE, 'core.py'), encoding='utf-8').read().split("\nout = open(")[0])
sys.stdout = io.TextIOWrapper(sys.__stdout__.buffer, encoding='utf-8', line_buffering=True)
R = f'C:/Projects/Data/exp20/{P}/repo/'; W = re.compile(r'\b([A-Za-z_]\w*)\b'); df = Counter(); C = f'C:/Projects/Data/exp21/{P}/df.json'
if os.path.exists(C): df.update(json.load(open(C)))
else:
    for x in every:
        try: df.update(set(W.findall(open(R + x, encoding='utf-8', errors='ignore').read())))
        except OSError: pass
    json.dump(df, open(C, 'w'))
cut = max(10, .02 * len(every)); rare = lambda w: df[w] <= cut
E = {}; B = Counter()
for a, v in l.items():
    a = n(a)
    if a in F: E[a] = {n(b): [w for w in r if rare(w)] for b, r in v.items() if n(b) in F and n(b) != a}; B[a] = sum(1 for b in v if n(b) in F); E[a] = {b: r for b, r in E[a].items() if r}
ind = Counter(b for v in E.values() for b in v); why = {}
for v in E.values():
    for b, r in v.items(): why.setdefault(b, Counter()).update(r)
out = open(os.path.join(HERE, 'out', P + '_rare.txt'), 'w', encoding='utf-8')
def say(x=''): print(x); print(x, file=out)
say(f'{P}: a name in more than {cut:.0f} of {len(every)} files links nothing; file pairs {sum(B.values())} -> {sum(map(len, E.values()))}'); c = 0; o = sorted(F, key=lambda x: (-ind[x], x)); say('## the foundation')
for i, x in enumerate(o[:30], 1): c += size[x]; say(f"{i:2} {x[-95:]:95} {ind[x]:4} | sum {c:6} | {', '.join(f'{w} {k}' for w, k in why[x].most_common(4))}")
s = set(o[:20]); say(f'   first 20: {sum(size[x] for x in s)} characters; {sum(bool(s & E.get(a, {}).keys()) for a in F - s)}/{len(F - s)} other files use it directly'); say('## the assembly (used by <= 2)')
for x in sorted((x for x in F if ind[x] <= 2), key=lambda x: (-len(E.get(x, {})), x))[:15]: say(f'   {x[-95:]:95} uses {len(E.get(x, {})):4}')
