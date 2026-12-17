"""exp21.8, a look after the run (a hint, not a proof): by kind of text, and where sqlfluff loses files. python after.py -> out/after.txt"""
import json, os, sys, collections as C
HERE = os.path.dirname(os.path.abspath(__file__)); sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, os.path.join(HERE, '..', 'exp21.7'))
from tune import sign
R = [json.loads(x) for x in open(os.path.join(HERE, 'out', 'per_task.jsonl'), encoding='utf-8')]
out = open(os.path.join(HERE, 'out', 'after.txt'), 'w', encoding='utf-8')
def say(x): print(x); print(x, file=out)
hit = lambda r, n: len(set(r[n][:10]) & set(r['gold']))
V = ('M + F', 'M + boyan → F')
say('### right files per task, each kind of text apart')
for p in ('sqlfluff', 'sonar', 'flink'):
    for s in dict.fromkeys(r['set'] for r in R if r['project'] == p):
        Q = [r for r in R if r['project'] == p and r['set'] == s]; m = [hit(r, 'M') for r in Q]
        say(f'{p:9} {s:24} M {sum(m):3} | ' + ' | '.join(f'{n} {sum(hit(r, n) for r in Q):3} ({sign(m, [hit(r, n) for r in Q])})' for n in V))
for name, f in (("developers' text", lambda s: s == 'title+description'), ('paraphrases', lambda s: s != 'title+description')):
    for n in V:
        a, b = C.Counter(), C.Counter()
        for r in R:
            if f(r['set']): k = r['project'], r['task']; a[k] += hit(r, 'M'); b[k] += hit(r, n)
        K = list(a); say(f'all, {name:17} M -> {n}: {sum(a.values())} -> {sum(b.values())}; {sign([a[k] for k in K], [b[k] for k in K])}')
for n in V:
    d, g = C.Counter(), {}
    for r in R:
        k = r['project'], r['task']; d[k] += hit(r, n) - hit(r, 'M'); g[k] = len(r['gold'])
    say(f'\n### M -> {n}: the size of the changes, files per task over the three texts')
    for p in ('sqlfluff', 'sonar', 'flink'):
        v = sorted(x for k, x in d.items() if k[0] == p and x); say(f'{p:9} {v}')
        for lab, t in (('1-3 right files', lambda x: x <= 3), ('4 and more', lambda x: x > 3)):
            w = [x for k, x in d.items() if k[0] == p and t(g[k])]; say(f'          tasks with {lab}: {len(w)}; sum of changes {sum(w):+}; {sum(x > 0 for x in w)} better / {sum(x < 0 for x in w)} worse')
