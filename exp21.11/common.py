"""exp21.11 - magura + (boyan -> BM25F) with ONE set of weights for every project, on the answers magura gave in exp21.8.
  python common.py    -> out/results.txt

Written down before the run (2026-12-16): weights path 10, definitions 10, callers 0, b 0.75 (exp21.7: the set chosen on the older
tasks of the three projects together). It may go into magura if it beats magura as it is, p < 0.05 on the right files per task over the
three projects, and is not worse on any project with p < 0.05. Against the projects' own weights (exp21.8) it is only a look."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'exp21.8'))
from chains import Project, W, rrf, sign
ONE = dict(path=10, defs=10, lines=0, b=.75); out = open(os.path.join(HERE, 'out', 'results.txt'), 'w', encoding='utf-8')
def say(x): print(x, flush=True); print(x, file=out, flush=True)
pool = {}; N = ('M', 'M + boyan → F, own weights', 'M + boyan → F, one set', 'M + F, one set', 'boyan → F alone, own weights', 'boyan → F alone, one set')
for p in ('sqlfluff', 'sonar', 'flink'):
    R = [json.loads(x) for x in open(os.path.join(HERE, '..', 'exp21.8', 'out', f'{p}_magura.jsonl'), encoding='utf-8')]; sets = list(dict.fromkeys(r['set'] for r in R))
    Q = {(s, c): {r['task']: r['query'] + ('\n' + ' '.join(r['words']) if c else '') for r in R if r['set'] == s} for s in sets for c in (0, 1)}
    X = Project(p, queries=Q); got = {n: {s: {} for s in sets} for n in N}
    for r in R:
        t, s = r['task'], r['set']
        if t not in X.gold: continue
        rank = lambda c, w: [X.files[i] for i in X.rank(X.words[s, c][t], w, 50)]; L = list(r['lists'].values()); own, one, plain = rank(1, W[p]), rank(1, ONE), rank(0, ONE); gold = {X.files[i] for i in X.gold[t]}
        for n, l in zip(N, (rrf(L), rrf([*L, own]), rrf([*L, one]), rrf([*L, plain]), own, one)): got[n][s][t] = len(gold & set(l[:10]))
    tasks = list(got['M'][sets[0]]); Z = {n: [sum(got[n][s].get(t, 0) for s in sets) for t in tasks] for n in N}; say(f'\n### {p}: {len(tasks)} tasks (queries with a right file | right files | per task against M)')
    for n in N: pool.setdefault(n, []).extend(Z[n]); say(f"{n:30} {sum(v > 0 for s in sets for v in got[n][s].values()):4} | {' · '.join(str(sum(got[n][s].values())) for s in sets):16} = {sum(Z[n]):3}" + ('' if n == 'M' else ' | ' + sign(Z['M'], Z[n])))
    del X
say('\n### All three')
for n in N[1:]: say(f"M -> {n}: {sum(pool['M'])} -> {sum(pool[n])}; {sign(pool['M'], pool[n])}")
say(f'own weights -> one set, in magura: {sign(pool[N[1]], pool[N[2]])}')
