"""exp21.3 - asked after the frozen run (2026-12-16, so a look, not a proof): BM25 (names split) voting with ONE svitovyd
search, without the other.   python pairs.py sqlfluff | sonar | flink   -> out/<project>_pairs.txt"""
import sys, os, json, sqlite3, functools
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__)); P = sys.argv[1]
sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, 'C:/Projects/svitovyd'); sys.path.insert(1, os.path.join(HERE, '..', 'exp21'))
import svitovyd.graph as G
from fast import Fast, rrf
from bm25 import BM25, split
SQ = P == 'sqlfluff'; CODE = 'C:/Projects/Data/exp21/sqlfluff/code' if SQ else f'C:/Projects/Data/exp20/{P}/repo'
mp = f'C:/Projects/Data/exp21/{P}/' + ('map_new.txt' if SQ else 'map.txt'); norm = lambda f: f.replace('\\', '/')
def sign(a, b):
    up = sum(y > x for x, y in zip(a, b)); dn = sum(y < x for x, y in zip(a, b)); n = up + dn
    return f'{up} better / {dn} worse, p={min(1, 2 * sum(comb(n, i) for i in range(min(up, dn) + 1)) / 2 ** n) if n else 1:.4f}'
first60 = lambda t, d: (t or '') + '\n' + ' '.join((d or '').split()[:60])
L = lambda f: [json.loads(x) for x in open(os.path.join(HERE, '..', f), encoding='utf-8')]
if SQ:
    db = sqlite3.connect('file:C:/Projects/Data/sqlfluff.db?mode=ro', uri=True)
    T = 'TASK' if db.execute("select 1 from sqlite_master where name='TASK'").fetchone() else 'TASKS'
    desc = {str(n): d for n, d in db.execute(f'select NAME, DESCRIPTION from "{T}"')}; A = L('exp16.5/tasks.jsonl'); gold = {str(x['task']): x['gold'] for x in A}
    SETS = {'title': {str(x['task']): x['title'] for x in A}, 'title+description': {str(x['task']): first60(x['title'], desc.get(str(x['task']))) for x in A},
            'newcomer': {str(x['task']): x['query'] for x in L('exp16.5/tasks_paraphrased.jsonl')}, 'qwen': {str(x['task']): x['query'] for x in L('exp16.5/tasks_qwen.jsonl')}}
else:
    A = L(f'exp20/{P}/tests.jsonl'); gold = {t: v['gold'] for t, v in json.load(open(os.path.join(HERE, '..', 'exp20', P, 'gold.json'), encoding='utf-8')).items()}
    SETS = {'title': {x['task']: x['title'] for x in A}, 'title+description': {x['task']: first60(x['title'], x['desc']) for x in A}}
    for n, f in (('general (qwen3.6)', 'generalized_qwen36'), ('general (ministral3b)', 'generalized_syn_ministral3b')): SETS[n] = {x['task']: first60(x['title'], x['desc']) for x in L(f'exp20/{P}/{f}.jsonl')}
F = Fast(mp); files = list(F.files); have = {norm(f) for f in files}
gold = {t: set(g) & have for t, g in gold.items()}; tasks = [t for t in gold if gold[t]]
FIND = {}                                             # find first, then free it: the big maps and BM25 do not fit together well
for s, Q in SETS.items():
    for t in tasks: FIND[s, t] = [norm(f) for f in F.find(Q[t], 50)]
    F.cache.clear()
del F
idx = G.load(mp); SEARCH = {(s, t): [norm(f['file']) for f in G.files_for_text(idx, Q[t], 50)['files']] for s, Q in SETS.items() for t in tasks}; G._cache.clear(); del idx
BS = BM25({norm(f): norm(f) + '\n' + open(os.path.join(CODE, f), encoding='utf-8', errors='ignore').read() for f in files}, split)
N = {'find': lambda a, b, c: b, 'BM25 split': lambda a, b, c: c, 'BM25 + find': lambda a, b, c: rrf(b, c), 'BM25 + search': lambda a, b, c: rrf(a, c), 'map + text (frozen)': rrf}
R = {n: {s: [] for s in SETS} for n in N}; MRR = dict.fromkeys(N, 0)
for s, Q in SETS.items():
    for t in tasks:
        c = BS.find(Q[t])
        for n, f in N.items():
            r = f(SEARCH[s, t], FIND[s, t], c)[:10]; R[n][s].append(len(gold[t] & set(r))); MRR[n] += next((1 / (i + 1) for i, x in enumerate(r) if x in gold[t]), 0)
out = open(os.path.join(HERE, 'out', f'{P}_pairs.txt'), 'w', encoding='utf-8')
def say(x): print(x, flush=True); print(x, file=out, flush=True)
say(f'# {P}: {len(tasks)} tasks; hit@10 for ' + ' | '.join(SETS))
Z = lambda n: [sum(map(bool, v)) for v in zip(*R[n].values())]
for n in N:
    h = [sum(map(bool, v)) for v in R[n].values()]
    say(f"{n:20} {h} sum {sum(h)} | gold files {sum(map(sum, R[n].values()))} | MRR {MRR[n] / len(tasks) / len(SETS):.3f}" + ('' if n == 'BM25 split' else f" | against BM25: {sign(Z('BM25 split'), Z(n))}"))
for s in SETS: say(f"   BM25 -> BM25 + find | {s}: found or not {sign([int(x > 0) for x in R['BM25 split'][s]], [int(x > 0) for x in R['BM25 + find'][s]])}; gold files {sign(R['BM25 split'][s], R['BM25 + find'][s])}")
say('frozen -> BM25 + find: ' + sign(Z('map + text (frozen)'), Z('BM25 + find')))
