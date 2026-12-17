"""exp21.5 - the author's idea (2026-12-16): how many files may define a name for it to link (1, 2, 5), with or without the
names that are only a bare word in the other file (expr). Size of the map, `find` and the votes. sqlfluff (draft project).
`search` reads only definitions: the same for every variant. svitovyd itself is not changed - its constant is set here."""
import sys, os, json, re, sqlite3, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, 'C:/Projects/svitovyd'); sys.path.insert(1, os.path.join(HERE, '..', 'exp21'))
import indexer_rules3 as IDX          # svitovyd's indexer as it was in this experiment
import svitovyd.graph as G, svitovyd.query as QQ
from fast import Fast, rrf
from bm25 import BM25, split
from math import comb
D = 'C:/Projects/Data/exp21/sqlfluff/'; CODE = D + 'code'; norm = lambda f: f.replace('\\', '/')
def sign(a, b):
    up = sum(y > x for x, y in zip(a, b)); dn = sum(y < x for x, y in zip(a, b)); n = up + dn
    return f'{up}/{dn} p={min(1, 2 * sum(comb(n, i) for i in range(min(up, dn) + 1)) / 2 ** n) if n else 1:.3f}'
def no_expr(t):
    out = []
    for ln in t.split('\n'):
        if ln.startswith('  links'):
            head, body = ln[:-1].split(' (', 1) if ln.count(' (') == 1 else ln[:-1].rsplit(' (', 1)
            keep = [r for r in body.split(', ') if not r.startswith('expr:')]
            if keep: out.append(f"{head} ({', '.join(keep)})")
        else: out.append(ln)
    return '\n'.join(out)
E16 = os.path.join(HERE, '..', 'exp16.5') + '/'; L = lambda f: [json.loads(x) for x in open(E16 + f, encoding='utf-8')]
A, P, Q = L('tasks.jsonl'), L('tasks_paraphrased.jsonl'), L('tasks_qwen.jsonl')
db = sqlite3.connect('file:C:/Projects/Data/sqlfluff.db?mode=ro', uri=True)
desc = {str(n): (d or '') for n, d in db.execute('select NAME, DESCRIPTION from "%s"' % ('TASK' if db.execute("select 1 from sqlite_master where name='TASK'").fetchone() else 'TASKS'))}
SETS = {'title': [(x['title'], x) for x in A], 'title+description': [(x['title'] + '\n' + ' '.join(desc.get(str(x['task']), '').split()[:60]), x) for x in A],
        'newcomer': [(x['query'], x) for x in P], 'qwen': [(x['query'], x) for x in Q]}
LOG = open(os.path.join(HERE, 'out', 'links.txt'), 'w', encoding='utf-8')
def say(*a): print(*a, flush=True); print(*a, file=LOG, flush=True)
base = None; BS = None
for n in (5, 2, 1):
    IDX.COMMON_NAME_FILES = n; t0 = time.time(); txt = IDX.build_map(CODE, 2); sec = time.time() - t0
    for ex in ((True, False) if n == 5 else (True, False)):
        mp = D + f'map_n{n}_{"all" if ex else "noexpr"}.txt'; t = txt if ex else no_expr(txt); open(mp, 'w', encoding='utf-8').write(t)
        d, l = QQ.parse_map(mp); have = {norm(f) for f in d}; F = Fast(mp)
        if BS is None:
            full = {norm(f): norm(f) + '\n' + open(os.path.join(CODE, f), encoding='utf-8', errors='ignore').read() for f in d}; BS = BM25(full, split); size = sum(map(len, full.values())); idx = G.load(mp)
            S = {q: [norm(f['file']) for f in G.files_for_text(idx, q, 50)['files']] for qs in SETS.values() for q, _ in qs}; BB = {q: BS.find(q) for q in S}; say(f'code {size / 1e6:.1f} M characters')
        res = {m: [] for m in ('find', 'dvozir', 'map + text')}; per = {m: [] for m in res}
        for sn, qs in SETS.items():
            c = dict.fromkeys(res, 0)
            for q, x in qs:
                g = set(x['gold']) & have
                if not g: continue
                f = [norm(y) for y in F.find(q, 50)]
                for m, r in (('find', f), ('dvozir', rrf(S[q], f)), ('map + text', rrf(S[q], f, BB[q]))):
                    k = len(g & set(r[:10])); per[m].append(k); c[m] += bool(k)
            for m in res: res[m].append(c[m])
        if base is None: base = per
        say(f"a name of <= {n} files links, {'with' if ex else 'without'} expr | map {len(t) / 1e6:5.1f} M, built in {sec:.0f} s")
        for m in res: say(f"    {m:11} hit@10 {res[m]} sum {sum(res[m])} | gold files {sum(per[m])} | against <= 5 with expr: {sign(base[m], per[m])}")
