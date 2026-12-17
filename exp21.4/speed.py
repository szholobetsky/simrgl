"""exp21.4 - the time of each step, apart: indexing (svitovyd's map, its keyword index, BM25) and a query (for `search`
also the keyword extraction alone). Run with nothing else on the machine.

  python speed.py flink | sonar | sqlfluff     -> out/<project>_speed.txt ; medians of 3 (indexing) and of 40 queries
"""
import sys, os, json, re, time, functools, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); P = sys.argv[1]
sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, 'C:/Projects/svitovyd'); sys.path.insert(1, os.path.join(HERE, '..', 'exp21'))
CODE = 'C:/Projects/Data/exp21/sqlfluff/code' if P == 'sqlfluff' else f'C:/Projects/Data/exp20/{P}/repo'
mp = f'C:/Projects/Data/exp21/{P}/' + ('map_new.txt' if P == 'sqlfluff' else 'map.txt')
import indexer_rules3 as IDX          # svitovyd's indexer as it was in this experiment
import svitovyd.graph as G, svitovyd.query as QQ
from fast import Fast, find_files
from bm25 import BM25, split
LOG = open(os.path.join(HERE, 'out', f'{P}_speed.txt'), 'w', encoding='utf-8')
def say(*a):
    print(*a, flush=True); print(*a, file=LOG, flush=True)
def med(label, f, n=3):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); r = f(); ts.append(time.perf_counter() - t)
    say(f'{label:58} {st.median(ts):8.2f} s'); return r
say(f'# {P}\n## Indexing')
med('svitovyd index: the map from the code', lambda: IDX.build_map(CODE, 2))
files = list(QQ.parse_map(mp)[0])
read = lambda: {f: f + '\n' + open(os.path.join(CODE, f), encoding='utf-8', errors='ignore').read() for f in files}
BS = med('BM25: read the same files + index, names split', lambda: BM25(read(), split))
say('\n## Once per start (a command line pays it every time)')
idx = med('svitovyd search: load the map', lambda: G.load(mp) if not hasattr(G.load, 'cache_clear') else (G.load.cache_clear(), G.load(mp))[1])
def words():
    for a in ('_parts', '_by_part', '_words', '_word_index'): 
        if a in getattr(idx, '__dict__', {}): delattr(idx, a)
    return G._word_index(idx)
t = time.perf_counter(); G._word_index(idx); say(f"{'svitovyd search: split every name of the map into words':58} {time.perf_counter() - t:8.2f} s")
pm = med('svitovyd find: read the map', lambda: QQ.parse_map(mp))
T = [json.loads(x) for x in open(os.path.join(HERE, '..', 'exp20', P, 'tests.jsonl'), encoding='utf-8')][:40]
QQ.parse_map = lambda m: pm
F = Fast(mp)
say('\n## One query, median of 40, everything loaded')
parts, by_part = G._word_index(idx)
def extract(text):
    """the first half of `search`: the text's words -> the identifiers they name (files_for_text's own steps)"""
    out = set()
    for m in G._TOKEN.finditer(text):
        w = m.group()
        if idx.def_where.get(w): out.add(w); continue
        q = frozenset(p for p in G._subwords(w) if len(p) >= G._MIN_PART)
        if q: out |= {x for x in by_part.get(min(q, key=lambda p: len(by_part.get(p, ()))), ()) if q <= parts[x]}
    return out
for name, text in (('title', lambda x: x['title']), ('title + 60 words', lambda x: x['title'] + '\n' + ' '.join((x['desc'] or '').split()[:60]))):
    for label, f in (('svitovyd search: keyword extraction only', extract), ('svitovyd search: whole', lambda q: G.files_for_text(idx, q, 50)),
                     ('svitovyd find: as shipped', lambda q: find_files(mp, q, 50)), ('svitovyd find: with an inverted index (fast.py)', lambda q: (F.cache.clear(), F.find(q, 50))),
                     ('BM25: names split', lambda q: BS.find(q))):
        ts = []
        for x in T:
            t = time.perf_counter(); f(text(x)); ts.append(time.perf_counter() - t)
        say(f'{name:17} {label:50} {st.median(ts) * 1000:9.1f} ms')
