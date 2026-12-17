"""exp21.9 - a look: search (the Task tab), find and BM25 put together as a set (UNION), not as a vote.
  python union.py sqlfluff | sonar | flink   -> out/<project>.txt
Every union is compared with BM25 alone given as many files as that union holds in that very task."""
import sys, os, json, collections as C
HERE = os.path.dirname(os.path.abspath(__file__)); P = sys.argv[1]
sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, 'C:/Projects/svitovyd'); sys.path.insert(1, os.path.join(HERE, '..', 'exp21')); sys.path.append(os.path.join(HERE, '..', 'exp21.7'))
import svitovyd.graph as G, svitovyd.query as QQ
from fast import Fast, rrf, find_files
from bm25 import BM25, split
from tune import sign, first60
CODE = f'C:/Projects/Data/exp20/{P}/repo/'; mp = f'C:/Projects/Data/exp21/{P}/map20_rules4.txt'; norm = lambda f: f.replace('\\', '/'); E = os.path.join(HERE, '..', 'exp20', P) + '/'
L = lambda f: [json.loads(x) for x in open(E + f, encoding='utf-8')]
T = L('tests.jsonl'); SETS = {'title': {x['task']: x['title'] or '' for x in T}, 'title+description': {x['task']: first60(x) for x in T}}
for n, f in (('general (qwen3.6)', 'generalized_qwen36'), ('general (ministral3b)', 'generalized_syn_ministral3b')):
    if os.path.exists(E + f + '.jsonl'): SETS[n] = {x['task']: first60(x) for x in L(f + '.jsonl')}
g = json.load(open(E + 'gold.json', encoding='utf-8')); ALL = 10 ** 9
F = Fast(mp); files = list(F.files); have = {norm(f) for f in files}; gold = {t: set(v['exists']) & have for t, v in g.items()}; tasks = [x['task'] for x in T if gold.get(x['task'])]
KEYS = [(s, t) for s in SETS for t in tasks]; at = {norm(f): i for i, f in enumerate(files)}
for q in list(SETS['title'].values())[:3]: assert [f['file'] for f in find_files(mp, q)['files']] == F.find(q)
import array; pack = lambda l: array.array('i', [at[f] for f in l])                       # whole rankings, kept small
FIND = {}
for s, t in KEYS:
    FIND[s, t] = pack(norm(f) for f in F.find(SETS[s][t], ALL))
    if len(F.cache) > 300: F.cache.clear()
del F
for k in [k for k in vars(QQ) if 'cache' in k.lower()]: getattr(QQ, k).clear() if hasattr(getattr(QQ, k), 'clear') else None
idx = G.load(mp); SEARCH = {(s, t): pack(norm(f['file']) for f in G.files_for_text(idx, SETS[s][t], len(files))['files']) for s, t in KEYS}; G._cache.clear(); del idx
want = {w for Q in SETS.values() for q in Q.values() for w in split(q)}
class Small(BM25):                                                                         # only the words somebody asks for
    def __init__(s, docs):
        s.tok = split; s.post = C.defaultdict(list); s.len = {}; s.k1 = 1.2; s.b = .75
        for f, t in docs:
            c = C.Counter(split(t)); s.len[f] = sum(c.values())
            for w in want.intersection(c): s.post[w].append((f, c[w]))
        s.N = len(s.len); s.av = sum(s.len.values()) / s.N
BS = Small((norm(f), norm(f) + '\n' + open(CODE + f, encoding='utf-8', errors='ignore').read()) for f in files); BM = {(s, t): pack(BS.find(SETS[s][t], ALL)) for s, t in KEYS}; del BS
GOLD = {t: {at[f] for f in gold[t]} for t in tasks}; nf = len(files)
out = open(os.path.join(HERE, 'out', f'{P}.txt'), 'w', encoding='utf-8')
def say(x=''): print(x, flush=True); print(x, file=out, flush=True)
miss = sum(len(set(g[t]['gold']) - gold[t]) for t in tasks)
say(f'# {P}: {len(tasks)} tasks, {nf} files on the map; texts: {" · ".join(SETS)}; changed files on the map {sum(map(len, GOLD.values()))} (and {miss} more the map does not hold: created by the task, or not read by svitovyd)')
for title, SS in [('all texts', list(SETS))] + [(s, [s]) for s in SETS]:
    K = [(s, t) for s in SS for t in tasks]; tot = sum(len(GOLD[t]) for _, t in K); say(f'\n## {title}: {len(K)} queries, {tot} right files')
    def line(name, R, base=None):
        h = [len(GOLD[t] & set(R[s, t])) for s, t in K]; a = [int(x > 0) for x in h]; full = sum(x == len(GOLD[t]) for x, (s, t) in zip(h, K)); size = sum(map(len, R.values())) / len(R)
        e = '' 
        if base is not None:
            b = [len(GOLD[t] & set(base[s, t])) for s, t in K]; z = lambda v: [sum(x for x, (_, u) in zip(v, K) if u == t) for t in tasks]; e = ' | against BM25 of the same size, right files per task: ' + sign(z(b), z(h)) + '; queries with a right file or not, per task: ' + sign(z([int(x > 0) for x in b]), z(a))
        say(f'{name:34} files {size:7.1f} | right files {sum(h):5} = {100 * sum(h) / tot:5.1f} % | a right file in {100 * sum(a) / len(K):5.1f} % | all of them in {100 * full / len(K):5.1f} %{e}')
    for k in (10, 50, 200, ALL):
        say(f'top {k if k < ALL else "without a limit"}')
        S3 = {'search': SEARCH, 'find': FIND, 'BM25': BM}; cut = {n: {x: set(v[x][:k]) for x in K} for n, v in S3.items()}
        for n, v in cut.items(): line('  ' + n, v)
        U = {x: cut['search'][x] | cut['find'][x] | cut['BM25'][x] for x in K}; same = {x: set(BM[x][:len(U[x])]) for x in K}
        line('  UNION of the three', U, same); line('  BM25 alone, as many files', same)
        if k < ALL: line('  the vote (RRF), as many files', {x: set(rrf(SEARCH[x][:200], FIND[x][:200], BM[x][:200])[:len(U[x])]) for x in K}, same)
        if k == 10: own = {n: sum(len(GOLD[x[1]] & (cut[n][x] - set().union(*(cut[m][x] for m in cut if m != n)))) for x in K) for n in cut}; say(f'  right files only one of them has: {own}')
