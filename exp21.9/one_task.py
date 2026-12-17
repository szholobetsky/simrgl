"""exp21.9 - one task by hand: which files hold at least one word of its title. No BM25, no map search: files are read, words looked up.
  python one_task.py <project> [task]     no task given: the first of the list with 2-5 changed files"""
import sys, os, json, re
HERE = os.path.dirname(os.path.abspath(__file__)); P = sys.argv[1]; sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, 'C:/Projects/svitovyd')
from svitovyd.query import parse_map
from svitovyd.graph import _COMMON
R = f'C:/Projects/Data/exp20/{P}/repo/'; E = os.path.join(HERE, '..', 'exp20', P) + '/'
files = [f.replace('\\', '/') for f in parse_map(f'C:/Projects/Data/exp21/{P}/map20_rules4.txt')[0]]; have = set(files)
gold = json.load(open(E + 'gold.json', encoding='utf-8')); T = [json.loads(x) for x in open(E + 'tests.jsonl', encoding='utf-8')]
G = lambda t: [f for f in gold[t['task']]['exists'] if f in have]
t = next(x for x in T if (x['task'] == sys.argv[2] if len(sys.argv) > 2 else 2 <= len(G(x)) <= 5)); g = G(t)
words = [w for w in dict.fromkeys(re.findall(r'[a-z]+|[0-9]+', re.sub(r'([a-z])([A-Z])', r'\1 \2', t['title']).lower())) if len(w) > 1 and w not in _COMMON]
print('task', t['task'], '|', t['title'], '\nwords:', ', '.join(words)); hold = {w: set() for w in words}
for f in files:
    s = set(re.findall(r'[a-z]+|[0-9]+', re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1 \2', re.sub(r'([a-z])([A-Z])', r'\1 \2', f + '\n' + open(R + f, encoding='utf-8', errors='ignore').read())).lower()))
    for w in words:
        if w in s: hold[w].add(f)
for w in words: print(f'  {w:16} in {len(hold[w]):6} files')
any_ = set().union(*hold.values()); print(f'at least one of the words: {len(any_)} of {len(files)} files ({100 * len(any_) / len(files):.0f} %)\nchanged files: {len(g)}, among those {sum(f in any_ for f in g)}')
rank = sorted(files, key=lambda f: -sum(f in h for h in hold.values()))
for f in g: n = sum(f in h for h in hold.values()); print(f'  {f}\n     words in it: {[w for w in words if f in hold[w]]}')
