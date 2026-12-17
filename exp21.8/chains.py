"""exp21.8 - BM25F as one more source of magura, asked directly or through a chain (PLAN.md).

  python chains.py ask sqlfluff | sonar | flink     magura as it is on every text -> out/<p>_magura.jsonl (goes on where it stopped)
  python chains.py score                             BM25F, its chains, the fusion -> out/results.txt, out/per_task.jsonl
  ... --check                                        the first 5 OLDER tasks only (a check of the script)
"""
import sys, os, json, math, time, collections as C
HERE = os.path.dirname(os.path.abspath(__file__)); sys.stdout.reconfigure(encoding='utf-8')
CHECK = '--check' in sys.argv; A = [a for a in sys.argv[1:] if not a.startswith('--')]; TAG = '_check' if CHECK else ''
sys.path[:0] = [os.path.join(HERE, '..', 'exp21.7'), 'C:/Projects/magura', 'C:/Projects/boyan', 'C:/Projects/gamayun', 'C:/Projects/simargl']
from tune import Project, GRID, sign, split, first60, _COMMON                       # puts C:/Projects/svitovyd first as well
from pathlib import Path
W = {'sqlfluff': dict(path=30, defs=30, lines=0, b=.4), 'sonar': dict(path=10, defs=0, lines=0, b=.75), 'flink': dict(path=3, defs=0, lines=0, b=.4)}
assert all(w in GRID for w in W.values())
J = lambda f: [json.loads(x) for x in open(os.path.join(HERE, '..', f), encoding='utf-8')]
DATA = 'C:/Projects/Data/exp20/'; MAP = lambda p: f'C:/Projects/Data/exp21/{p}/map20_rules4.txt'
def texts(p):
    T = sorted(J(f'exp20/{p}/tests.jsonl'), key=lambda x: (x['first'], x['task'])); T = T[:5] if CHECK else T[100:]; keep = {x['task'] for x in T}
    Q = {'title+description': {x['task']: first60(x) for x in T}}
    if CHECK: return Q
    if p == 'sqlfluff':
        for n, f in (('newcomer', 'tasks_paraphrased'), ('qwen2.5-coder:3b', 'tasks_qwen')): Q[n] = {str(x['task']): x['query'] for x in J(f'exp16.5/{f}.jsonl') if str(x['task']) in keep}
    else:
        for n, f in (('general (qwen3.6)', 'generalized_qwen36'), ('general (ministral3b)', 'generalized_syn_ministral3b')): Q[n] = {x['task']: first60(x) for x in J(f'exp20/{p}/{f}.jsonl') if x['task'] in keep}
    return Q
def ask(p):
    from magura import consensus as M
    from svitovyd import graph as G
    D = DATA + p + '/'; g = next(Path(D + 'gamayun_home').glob('*/triples.txt')).parent
    src = {'store': D + 'simargl', 'project': 'default', 'gamayun': str(g), 'map': MAP(p), 'glossary': None, 'boyan': D + 'boyan', 'notes': []}
    out = os.path.join(HERE, 'out', f'{p}_magura{TAG}.jsonl'); done = {(r['set'], r['task']) for r in map(json.loads, open(out, encoding='utf-8'))} if os.path.exists(out) else set()
    with open(out, 'a', encoding='utf-8') as f:
        for s, Q in texts(p).items():
            t0 = time.time()
            for n, (t, q) in enumerate(Q.items(), 1):
                if (s, t) in done: continue
                r = M.consensus(q, D + 'repo', sources=dict(src), k=50, top=10)
                if r['errors'] or set(r['used']) != {'simargl', 'gamayun', 'svitovyd', 'boyan'}: sys.exit(f'{p} {t}: {r["errors"]} {r["used"]}')
                lists = {}                                                          # as consensus itself cleans them before the fusion
                for tool, v in r['tools'].items():
                    lists[tool] = list(dict.fromkeys(x for y in v if not M.hidden(x := y.get('now') or y['file']) and os.path.isfile(D + 'repo/' + x)))
                assert [x['file'] for x in M._fuse(lists)][:10] == [x['file'] for x in r['fused']][:10], (p, t)
                words = r['boyan']['words']; ids = [x for f in G.files_for_text(G.load(src['map']), q + '\n' + ' '.join(words), 50)['files'] for x in f['names']]   # the code names svitovyd matched, its best files first
                f.write(json.dumps({'set': s, 'task': t, 'query': q, 'words': words, 'ids': list(dict.fromkeys(ids))[:20], 'lists': lists}, ensure_ascii=False) + '\n'); f.flush()
            print(p, s, len(Q), f'{time.time() - t0:.0f} s', flush=True)
def rrf(lists, k=60):
    sc = C.defaultdict(float)
    for l in lists:
        for i, f in enumerate(l[:50], 1): sc[f] += 1 / (k + i)
    return sorted(sc, key=lambda f: -sc[f])
CH = ('F', 'boyan → F', 'boyan → keyword → F', 'magura → F'); NAMES = ['M', *[f'M + {c}' for c in CH], *CH]
def score(P):
    import svitovyd.query as QQ
    out = open(os.path.join(HERE, 'out', f'results{TAG}.txt'), 'w', encoding='utf-8'); per = open(os.path.join(HERE, 'out', f'per_task{TAG}.jsonl'), 'w', encoding='utf-8')
    def say(x): print(x, flush=True); print(x, file=out, flush=True)
    pool = {n: [] for n in NAMES}; hits = {n: [] for n in NAMES}
    for p in P:
        R = [json.loads(x) for x in open(os.path.join(HERE, 'out', f'{p}_magura{TAG}.jsonl'), encoding='utf-8')]
        defs = {f.replace('\\', '/'): v for f, v in QQ.parse_map(MAP(p))[0].items()}; parts = {f: set(split(f + ' ' + ' '.join(v))) for f, v in defs.items()}
        df = C.Counter(w for v in parts.values() for w in v)
        def like(files, own):                                                       # the words of magura's first five files: rare, and said by several of them
            sc = C.Counter()
            for i, f in enumerate(files, 1):
                for w in parts.get(f, ()):
                    if w not in own and w not in _COMMON and len(w) > 2 and not w.isdigit(): sc[w] += math.log(len(parts) / df[w]) / (60 + i)
            return [w for w, _ in sc.most_common(20)]
        for r in R:
            r['M'] = rrf(r['lists'].values()); b = r['query'] + '\n' + ' '.join(r['words'])
            r['q'] = {'F': r['query'], 'boyan → F': b, 'boyan → keyword → F': b + ' ' + ' '.join(r['ids']), 'magura → F': r['query'] + '\n' + ' '.join(like(r['M'][:5], set(split(r['query']))))}
        X = Project(p, queries={(r['set'], c): {} for r in R for c in CH} | {(s, c): {r['task']: r['q'][c] for r in R if r['set'] == s} for s in {r['set'] for r in R} for c in CH})
        tasks = list(X.gold); sets = list(dict.fromkeys(r['set'] for r in R)); got = {n: {s: {} for s in sets} for n in NAMES}
        for r in R:
            if r['task'] not in X.gold: continue
            gold = {X.files[i] for i in X.gold[r['task']]}; o = {'M': r['M']}
            for c in CH: o[c] = [X.files[i] for i in X.rank(X.words[r['set'], c][r['task']], W[p], 50)]; o[f'M + {c}'] = rrf([*r['lists'].values(), o[c]])
            for n in NAMES: got[n][r['set']][r['task']] = [i for i, f in enumerate(o[n][:10]) if f in gold]
            per.write(json.dumps({'project': p, 'set': r['set'], 'task': r['task'], 'gold': sorted(gold), **{n: o[n][:10] for n in NAMES}}, ensure_ascii=False) + '\n')
        Z = {n: [sum(len(got[n][s].get(t, ())) for s in sets) for t in tasks if t in got['M'][sets[0]]] for n in NAMES}
        say(f"\n### {p}: {len(Z['M'])} tasks; texts: {' · '.join(sets)}   (tasks with a right file in the top 10 | right files | MRR | right files per task against M)")
        for n in NAMES:
            h = [sum(map(bool, got[n][s].values())) for s in sets]; k = [sum(map(len, got[n][s].values())) for s in sets]; m = [1 / (v[0] + 1) if v else 0 for s in sets for v in got[n][s].values()]
            say(f"{n:24} {' · '.join(map(str, h)):15} = {sum(h):3} | {' · '.join(map(str, k)):15} = {sum(k):3} | {sum(m) / len(m):.3f}" + ('' if n == 'M' else f" | {sign(Z['M'], Z[n])}")); pool[n] += Z[n]
        say(f"   the chain in magura, M + F -> M + boyan → F: {sign(Z['M + F'], Z['M + boyan → F'])}; BM25F alone, F -> boyan → F: {sign(Z['F'], Z['boyan → F'])}")
        del X
    say('\n### All projects, one number per task')
    for a, b in [('M', f'M + {c}') for c in CH] + [('M + F', f'M + {c}') for c in CH[1:]] + [('F', c) for c in CH[1:]] + [('M', 'F'), ('M', 'boyan → F')]: say(f'{a} -> {b}: {sum(pool[a])} -> {sum(pool[b])} files; {sign(pool[a], pool[b])}')
if __name__ == '__main__':
    ask(A[1]) if A[0] == 'ask' else score(A[1:] or ['sqlfluff', 'sonar', 'flink'])
