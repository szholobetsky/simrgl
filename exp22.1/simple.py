"""exp22.1, a look after the run: no rules at all - the folders of the files magura found (without bm25, to be quick), 1 / rank summed. -> out/simple.txt"""
import sys, os, json, posixpath
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, 'C:/Projects/boyan'); sys.path.insert(0, os.path.join(HERE, '..', 'exp21.7'))
from tune import sign
from boyan import gaps
from boyan.search import open_index
out = open(os.path.join(HERE, 'out', 'simple.txt'), 'w', encoding='utf-8'); d1 = posixpath.dirname
def say(x): print(x); print(x, file=out)
def rrf(L):
    s = defaultdict(float)
    for l in L:
        for i, f in enumerate(l[:50], 1): s[f] += 1 / (60 + i)
    return sorted(s, key=lambda f: -s[f])
for p in ('sqlfluff', 'sonar', 'flink'):
    D = f'C:/Projects/Data/exp20/{p}/'; G = json.load(open(os.path.join(HERE, '..', 'exp20', p, 'gold.json'), encoding='utf-8')); rules = open_index(D + 'boyan').gap_rules; per = defaultdict(list); right = defaultdict(lambda: [0, 0]); n = 0
    for r in map(json.loads, open(os.path.join(HERE, '..', 'exp21.8', 'out', f'{p}_magura.jsonl'), encoding='utf-8')):
        g = G[r['task']]; new = [f for f in g['gold'] if f not in set(g['exists']) and not any(x.startswith('.') for x in f.split('/')) and os.path.isdir(D + 'repo/' + d1(f))]
        if not new: continue
        n += len(new); top = rrf(r['lists'].values())[:10]; s = defaultdict(float)
        for i, f in enumerate(top, 1): s[d1(f)] += 1 / i
        P = {'rules': [x['folder'] for x in gaps.propose(rules, top, '', lambda d: [], folders=3)], "found files' folders": sorted(s, key=lambda d: -s[d])[:3]}
        for k, F in P.items(): per[k].append(sum(d1(f) in F for f in new)); right[k][0] += sum(any(d1(f) == d for f in new) for d in F); right[k][1] += len(F)
    say(f'{p}: {n} created files in folders that existed, 3 texts together, 3 folders each')
    for k in per: say(f'  {k:22} reached {sum(per[k])} ({sum(per[k]) / n:.0%}) | tasks x texts with a hit {sum(v > 0 for v in per[k])}/{len(per[k])} | folders right {right[k][0]}/{right[k][1]}')
    a, b = per.values(); say('  rules -> folders: ' + sign(a, b))
