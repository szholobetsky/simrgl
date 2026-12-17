"""exp21.11 - does the index on disk (svitovyd bm25: SQLite FTS5) find the same as BM25F in memory (exp21.7), the same weights?
  python disk.py sqlfluff sonar flink    -> out/disk.txt (the 100 newer tasks x 3 texts, as typed and with boyan's words)"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'exp21.8'))
from chains import Project, rrf, sign
from svitovyd import bm25 as B
ONE = dict(path=10, defs=10, lines=0, b=.75); out = open(os.path.join(HERE, 'out', 'disk.txt'), 'a', encoding='utf-8')
def say(x): print(x, flush=True); print(x, file=out, flush=True)
for p in sys.argv[1:]:
    db = f'C:/Projects/Data/exp21/{p}/bm25.db'; t = time.time(); n = B.build(f'C:/Projects/Data/exp20/{p}/repo', db, log=lambda s: None)
    say(f"\n### {p}: {n['files']} files, text {n['code'] / 1e6:.1f} M characters, index {n['size'] / 1e6:.1f} MB, built in {time.time() - t:.0f} s")
    R = [json.loads(x) for x in open(os.path.join(HERE, '..', 'exp21.8', 'out', f'{p}_magura.jsonl'), encoding='utf-8')]; sets = list(dict.fromkeys(r['set'] for r in R))
    Q = {(s, c): {r['task']: r['query'] + ('\n' + ' '.join(r['words']) if c else '') for r in R if r['set'] == s} for s in sets for c in (0, 1)}
    X = Project(p, queries=Q); res = {}; same = []; ms = []
    for r in R:
        t, s = r['task'], r['set']
        if t not in X.gold: continue
        gold = {X.files[i] for i in X.gold[t]}; L = list(r['lists'].values())
        for c in (0, 1):
            mem = [X.files[i] for i in X.rank(X.words[s, c][t], ONE, 50)]; t0 = time.time(); dsk = [f['file'] for f in B.search(db, Q[s, c][t], 50)['files']]; ms.append(time.time() - t0)
            same.append(len(set(mem[:10]) & set(dsk[:10])))
            for k, l in (('memory', mem), ('disk', dsk)):
                res.setdefault(('alone', c, k), {}).setdefault(t, []).append(len(gold & set(l[:10]))); res.setdefault(('in magura', c, k), {}).setdefault(t, []).append(len(gold & set(rrf([*L, l])[:10])))
    say(f'the same files in the two top 10s: {sum(same) / len(same):.1f} of 10; a question {1000 * sorted(ms)[len(ms) // 2]:.0f} ms (median)')
    for w in ('alone', 'in magura'):
        for c in (0, 1):
            a, b = ([sum(v) for v in res[w, c, k].values()] for k in ('memory', 'disk')); say(f"{w:10}{'+ boyan words' if c else 'as typed':14} memory {sum(a)} | disk {sum(b)} | {sign(a, b)}")
    del X
