"""exp23 - svitovyd's map of rules 5 (code without comments, strings, import paths; a name used in > 2 % of the files links nothing)
against rules 4 (exp21/indexer_rules4.py), on exp20's tasks: size, links, the search.
Criterion, written before the run: on no project is search or find significantly worse (sign test per task, gold files in the top 10
summed over the four texts, p < 0.05).
  python rules5.py sqlfluff | sonar | flink    -> out/<p>_rules5.txt, C:/Projects/Data/exp21/<p>/map20_rules5.txt"""
import sys, os, json, time
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__)); P = sys.argv[1]
sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, 'C:/Projects/svitovyd'); sys.path.insert(1, os.path.join(HERE, '..', 'exp21'))
import svitovyd.indexer as NEW, indexer_rules4 as OLD, svitovyd.graph as G, svitovyd.query as Q
from fast import Fast, rrf
CODE = f'C:/Projects/Data/exp20/{P}/repo'; D = f'C:/Projects/Data/exp21/{P}/'; E20 = os.path.join(HERE, '..', 'exp20', P) + '/'; norm = lambda f: f.replace('\\', '/')
LOG = open(os.path.join(HERE, 'out', P + '_rules5.txt'), 'w', encoding='utf-8')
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
per = {}
for way, I in (('rules4', OLD), ('rules5', NEW)):
    mp = D + (f'map_{way}.txt' if P == 'sqlfluff' else f'map20_{way}.txt')
    if not (way == 'rules4' and os.path.exists(mp)):
        t0 = time.time(); txt = I.build_map(CODE, 2); open(mp, 'w', encoding='utf-8').write(txt); say(f'{way}: built in {time.time() - t0:.0f} s')
    d, l = Q.parse_map(mp); have = {norm(f) for f in d}; names = {w for v in l.values() for r in v.values() for w in r}
    say(f'\n{way}: {os.path.getsize(mp) / 1e6:.2f} MB, {len(d)} files, {sum(map(len, d.values()))} definitions, {sum(map(len, l.values()))} linked pairs, {sum(len(r) for v in l.values() for r in v.values())} names in them')
    idx = G.load(mp); F = Fast(mp); tasks = [t for t in T if gold[t] & have]; R = {m: {s: [] for s in SETS} for m in ('search', 'find', 'both')}
    for s, qs in SETS.items():
        for t in tasks:
            a = [norm(f['file']) for f in G.files_for_text(idx, qs[t], 50)['files']]; b = [norm(f) for f in F.find(qs[t], 50)]
            if len(F.cache) > 800: F.cache.clear()
            for m, r in (('search', a), ('find', b), ('both', rrf(a, b))): R[m][s].append(len(set(r[:10]) & gold[t]))
    for m in R: say(f'  {m:6} | tasks with a file in the top 10 {[sum(map(bool, v)) for v in R[m].values()]} sum {sum(sum(map(bool, v)) for v in R[m].values())} | gold files {sum(map(sum, R[m].values()))}')
    per[way] = R
say(f'\n{len(tasks)} tasks; rules4 -> rules5, gold files per task over the four texts:')
for m in per['rules4']: say(f"  {m:6} {sign(*[[sum(x) for x in zip(*per[w][m].values())] for w in ('rules4', 'rules5')])}")
