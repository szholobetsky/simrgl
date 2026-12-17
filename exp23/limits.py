"""exp23 - the article's table 3 on the map of rules 5, three projects: a name links when <= 5 / 2 / 1 files define it, with and without
the rule "a name used in > 2 % of the files links nothing". `find`, the tasks and texts of rules5.py. svitovyd is not changed.
  python limits.py sqlfluff | sonar | flink    -> out/<p>_limits.txt"""
import sys, os, json, time
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__)); P = sys.argv[1]
sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, 'C:/Projects/svitovyd'); sys.path.insert(1, os.path.join(HERE, '..', 'exp21'))
import svitovyd.indexer as NEW, svitovyd.graph as G, svitovyd.query as Q
from fast import Fast, rrf
CODE = f'C:/Projects/Data/exp20/{P}/repo'; D = f'C:/Projects/Data/exp21/{P}/'; E20 = os.path.join(HERE, '..', 'exp20', P) + '/'; norm = lambda f: f.replace('\\', '/')
LOG = open(os.path.join(HERE, 'out', P + '_limits.txt'), 'w', encoding='utf-8')
def say(*a): print(*a, flush=True); print(*a, file=LOG, flush=True)
def sign(a, b):
    up = sum(y > x for x, y in zip(a, b)); dn = sum(y < x for x, y in zip(a, b)); n = up + dn
    return f'{up} better / {dn} worse, p={min(1, 2 * sum(comb(n, i) for i in range(min(up, dn) + 1)) / 2 ** n) if n else 1:.4f}'
L = lambda f: {x['task']: x for x in (json.loads(y) for y in open(E20 + f, encoding='utf-8'))}
long = lambda x: (x['title'] or '') + '\n' + ' '.join((x['desc'] or '').split()[:60])
if P == 'sqlfluff':                                            # the tasks and the code of exp16.5, as in exp21.1 and exp21.5
    import sqlite3
    CODE = D + 'code'; E16 = os.path.join(HERE, '..', 'exp16.5') + '/'; db = sqlite3.connect('file:C:/Projects/Data/sqlfluff.db?mode=ro', uri=True)
    tab = 'TASK' if db.execute("select 1 from sqlite_master where name='TASK'").fetchone() else 'TASKS'; desc = {str(n): x or '' for n, x in db.execute(f'select NAME, DESCRIPTION from "{tab}"')}
    J = lambda f: {str(x['task']): x for x in (json.loads(y) for y in open(E16 + f, encoding='utf-8'))}
    T, N, W = J('tasks.jsonl'), J('tasks_paraphrased.jsonl'), J('tasks_qwen.jsonl'); gold = {t: set(x['gold']) for t, x in T.items()}
    SETS = {'title': {t: x['title'] for t, x in T.items()}, 'title+description': {t: long({'title': x['title'], 'desc': desc.get(t)}) for t, x in T.items()},
            'newcomer': {t: N[t]['query'] for t in T}, 'qwen': {t: W[t]['query'] for t in T}}
else:
    T = L('tests.jsonl'); S1, S2 = L('generalized_qwen36.jsonl'), L('generalized_syn_ministral3b.jsonl')
    gold = {t: set(v['gold']) for t, v in json.load(open(E20 + 'gold.json', encoding='utf-8')).items()}
    SETS = {'title': {t: x['title'] for t, x in T.items()}, 'title+description': {t: long(x) for t, x in T.items()},
            'general (qwen3.6)': {t: long(S1[t]) for t in T}, 'general (ministral3b)': {t: long(S2[t]) for t in T}}
base = None
for k, share in ((5, 1), (5, .02), (2, 1), (2, .02), (1, .02)):
    NEW.COMMON_NAME_FILES, NEW.COMMON_SHARE = k, share; txt = NEW.build_map(CODE, 2); mp = D + 'limits.txt'; open(mp, 'w', encoding='utf-8').write(txt)
    d, l = Q.parse_map(mp); have = {norm(f) for f in d}; F = Fast(mp); tasks = [t for t in T if gold[t] & have]; R = []
    for qs in SETS.values():
        r = []
        for t in tasks:
            r.append(len({norm(f) for f in F.find(qs[t], 50)[:10]} & gold[t]))
            if len(F.cache) > 800: F.cache.clear()
        R.append(r)
    per = [sum(x) for x in zip(*R)]; base = base or per
    say(f"<= {k} files, {'2 % rule' if share < 1 else 'no 2 % rule'} | {len(txt) / 1e6:.2f} M characters | {sum(map(len, l.values()))} pairs | tasks of {len(tasks)}: {[sum(map(bool, r)) for r in R]} sum {sum(sum(map(bool, r)) for r in R)} | gold files {sum(per)} | against the first: {sign(base, per)}")
os.remove(mp)
