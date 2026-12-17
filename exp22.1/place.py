"""exp22.1 - where a task creates files: on three projects, from boyan's own files and from magura's (the block "may need creating").
  python place.py    -> out/results.txt, out/rows.jsonl

Written down before the run (2026-12-16). Data: exp21.8's saved answers (each project's newer tasks x 3 texts), boyan's indexes made of the
past only, the product's own function boyan.gaps.propose as it is (MIN_SCORE, at most 2 folders), and the same with 3 folders.
Created = a task's gold file that is not in the code before the tasks (exp20's gold minus exists; one another new task had created
counts as created too), dot paths out. Anchors: boyan's own first 10 files; magura's first 10 (its lists + svitovyd bm25).
Questions: (1) the share of created files whose folder is proposed, and how many of them lie in a folder that did not exist (out of
reach for the rules); (2) false alarms: how often the block appears for a task that creates nothing; (3) boyan's files against magura's, per task."""
import sys, os, json, posixpath
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, '..', 'exp21.7'), 'C:/Projects/boyan', 'C:/Projects/svitovyd']
from tune import sign
from boyan import gaps
from boyan.search import open_index
from svitovyd import bm25 as B
from collections import defaultdict
def rrf(L, k=60):
    s = defaultdict(float)
    for l in L:
        for i, f in enumerate(l[:50], 1): s[f] += 1 / (k + i)
    return sorted(s, key=lambda f: -s[f])
hidden = lambda p: any(x.startswith('.') for x in p.split('/'))
out = open(os.path.join(HERE, 'out', 'results.txt'), 'w', encoding='utf-8'); rows = open(os.path.join(HERE, 'out', 'rows.jsonl'), 'w', encoding='utf-8')
def say(x): print(x, flush=True); print(x, file=out, flush=True)
for p in ('sqlfluff', 'sonar', 'flink'):
    D = f'C:/Projects/Data/exp20/{p}/'; rules = open_index(D + 'boyan').gap_rules; gold = json.load(open(os.path.join(HERE, '..', 'exp20', p, 'gold.json'), encoding='utf-8'))
    R = [json.loads(x) for x in open(os.path.join(HERE, '..', 'exp21.8', 'out', f'{p}_magura.jsonl'), encoding='utf-8')]; sets = list(dict.fromkeys(r['set'] for r in R)); db = f'C:/Projects/Data/exp21/{p}/bm25.db'
    cache = {}
    def ff(d):
        if d not in cache: q = D + 'repo/' + d; cache[d] = [f for f in os.listdir(q) if os.path.isfile(q + '/' + f)] if os.path.isdir(q) else []
        return cache[d]
    say(f'\n### {p}: {sum(len(v) for v in rules.values())} rules, {len(rules)} files with rules')
    for s in sets:
        S = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0, 0]); per = defaultdict(list); n = nt = none = nodir = 0; files_all = 0
        for r in R:
            if r['set'] != s: continue
            g = gold[r['task']]; new = [f for f in g['gold'] if f not in set(g['exists']) and not hidden(f)]; files_all += sum(not hidden(f) for f in g['gold']); n += len(new); nt += bool(new); none += not new
            nodir += sum(not os.path.isdir(D + 'repo/' + posixpath.dirname(f)) for f in new)
            bm = [f['file'] for f in B.search(db, r['query'] + '\n' + ' '.join(r['words']), 50)['files']]
            A = {'boyan': r['lists'].get('boyan', [])[:10], 'magura': rrf([*r['lists'].values(), bm])[:10]}
            for a, anchors in A.items():
                for k in (2, 3):
                    P = gaps.propose(rules, anchors, r['query'], ff, folders=k); F = [x['folder'] for x in P]; hit = [f for f in new if posixpath.dirname(f) in F]; c = S[a, k]
                    c[0] += len(hit); c[1] += bool(hit); c[2] += bool(P) and not new; c[3] += bool(P) and bool(new); c[4] += len(F); c[5] += sum(any(posixpath.dirname(f) == d for f in new) for d in F)
                    c[6] += sum(posixpath.splitext(f)[1] in next(x['exts'] for x in P if x['folder'] == posixpath.dirname(f)) for f in hit); per[a, k].append(len(hit))
                    if k == 2: rows.write(json.dumps({'project': p, 'set': s, 'task': r['task'], 'anchors': a, 'created': new, 'proposed': [[x['folder'], x['exts'], x['score']] for x in P]}, ensure_ascii=False) + '\n')
        say(f'{s}: {nt} tasks create {n} of their {files_all} files ({n / max(1, files_all):.0%}; {nodir} in folders that did not exist), {none} tasks create nothing')
        for (a, k), c in S.items():
            say(f'  {a:7} {k} folders | created files in a proposed folder {c[0]:4} ({c[0] / max(1, n):.0%}; of the reachable {c[0] / max(1, n - nodir):.0%}) | tasks {c[1]:3} of {nt} | extension right {c[6]}/{c[0]} | shown: creating tasks {c[3]}/{nt}, others {c[2]}/{none} | proposed folders right {c[5]}/{c[4]}')
        say(f'  boyan -> magura, 2 folders, created files reached per task: {sign(per["boyan", 2], per["magura", 2])}')
