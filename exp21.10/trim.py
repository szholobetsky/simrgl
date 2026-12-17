"""exp21.10 - the author: a name met everywhere (add, toString, the same own check in every method) tells nothing - leave it out.
  python trim.py sqlfluff | sonar | flink     -> out/<p>_trim.txt
The definitions stay; only what a method uses is dropped, when more than a share of the files use it (counted by the last word: list.add -> add)."""
import sys, os, json, re, collections as C
HERE = os.path.dirname(os.path.abspath(__file__)); P = sys.argv[1]; sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, 'C:/Projects/svitovyd'); sys.path.insert(1, os.path.join(HERE, '..', 'exp21')); sys.path.append(os.path.join(HERE, '..', 'exp21.7'))
from bm25 import BM25, split
from tune import sign, first60
E = os.path.join(HERE, '..', 'exp20', P) + '/'; HEAD = re.compile(r'(\s*)((?:[\w.-]+:\d+ ?)?)(.*)')
F = {}; f = None
for line in open(f'C:/Projects/Data/exp21/{P}/digest.txt', encoding='utf-8'):
    line = line.rstrip('\n')
    if not line: f = None
    elif f is None: f = F.setdefault(line, [])
    else: a, h, r = HEAD.match(line).groups(); f.append((a, h, [x for x in r.split(', ') if x]))
last = lambda x: x.rsplit('.', 1)[-1]; df = C.Counter(w for v in F.values() for w in {last(x) for *_, r in v for x in r})
L = lambda f: [json.loads(x) for x in open(E + f, encoding='utf-8')]; T = L('tests.jsonl')
SETS = {'title': {x['task']: x['title'] or '' for x in T}, 'title+description': {x['task']: first60(x) for x in T}}
for n, g in (('general (qwen3.6)', 'generalized_qwen36'), ('general (ministral3b)', 'generalized_syn_ministral3b')):
    if os.path.exists(E + g + '.jsonl'): SETS[n] = {x['task']: first60(x) for x in L(g + '.jsonl')}
want = {w for Q in SETS.values() for q in Q.values() for w in split(q)}; gj = json.load(open(E + 'gold.json', encoding='utf-8'))
gold = {t: set(v['exists']) & set(F) for t, v in gj.items()}; tasks = [x['task'] for x in T if gold.get(x['task'])]; base = None
final = open(f'C:/Projects/Data/exp21/{P}/digest_1.txt', 'w', encoding='utf-8')
out = open(os.path.join(HERE, 'out', f'{P}_trim.txt'), 'w', encoding='utf-8')
def say(x=''): print(x, flush=True); print(x, file=out, flush=True)
say(f'# {P}: {len(F)} files, {len(tasks)} tasks; the most used names (files): ' + ', '.join(f'{w} {n}' for w, n in df.most_common(40)))
for share in (1, .05, .02, .01, .005, .002):
    lim = share * len(F); b = BM25({'x': 'x'}, split); b.post = C.defaultdict(list); b.len = {}; size = 0
    for f, v in F.items():
        t = '\n'.join(a + h + ', '.join(x for x in r if df[last(x)] <= lim) for a, h, r in v); t = re.sub(r'\n\s*(?=\n)', '', t).strip('\n'); size += len(t) + len(f) + 2
        if share == .01: final.write(f'\n{f}\n{t}\n')
        c = C.Counter(split(f + '\n' + re.sub(r':\d+', '', t))); b.len[f] = sum(c.values())
        for w in want.intersection(c): b.post[w].append((f, c[w]))
    b.N = len(b.len); b.av = sum(b.len.values()) / b.N; H = {s: [len(gold[t] & set(b.find(Q[t], 10))) for t in tasks] for s, Q in SETS.items()}; z = [sum(x) for x in zip(*H.values())]; base = base or z
    say(f"{'everything kept' if share == 1 else f'used in <= {100 * share:g} % of files':28} dropped names {sum(n > lim for n in df.values()):5} | {size / 1e6:5.1f} M characters | queries {sum(sum(map(bool, h)) for h in H.values())} | right files {sum(z)}" + ('' if z is base else ' | ' + sign(base, z)))
