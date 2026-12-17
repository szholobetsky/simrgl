"""exp21.10 - where a word lives: the class and only those of its methods that hold it.   python show.py <project> <words ...> [--top 5]"""
import sys, os, re, math, collections as C
HERE = os.path.dirname(os.path.abspath(__file__)); sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, 'C:/Projects/svitovyd'); sys.path.insert(1, os.path.join(HERE, '..', 'exp21'))
from bm25 import split
A = sys.argv[1:]; top = int(A.pop(A.index('--top') + 1)) if '--top' in A else 5; A = [a for a in A if a != '--top']; q = set(split(' '.join(A[1:])))
files = {}; f = None; new = True
for line in open(f'C:/Projects/Data/exp21/{A[0]}/digest_1.txt', encoding='utf-8'):
    line = line.rstrip('\n')
    if not line: new = True; continue
    if new: f = files[line] = []; new = False; cls = None; continue
    if line[0] != ' ' and re.match(r'[\w-]+:\d+ ', line + ' '): cls = line.split(' ')[0]
    f.append((cls, line, q & set(split(line))))
df = C.Counter(w for v in files.values() for w in set().union(*(h for *_, h in v)) if v); idf = {w: math.log(1 + len(files) / (1 + df[w])) for w in q}
s = lambda h: sum(idf[w] for w in h); best = sorted((f for f, v in files.items() if any(h for *_, h in v)), key=lambda f: (-max(s(h) for *_, h in files[f]), -sum(s(h) for *_, h in files[f]), f))
print(f"{len(best)} files hold: {', '.join(f'{w} ({df[w]})' for w in sorted(q))}")
for f in best[:top]:
    v = files[f]; hit = [(c, l, h) for c, l, h in v if h]; print(f'\n{f}   ({len(hit)} of {len(v)} definitions)'); last = None
    for c, l, h in sorted(hit, key=lambda x: -s(x[2]))[:6]:
        n, _, r = l.strip().partition(' ') if re.match(r'\s*[\w-]+:\d+', l) else ('(top)', '', l); r = [x for x in r.split(', ') if q & set(split(x))]
        if l[0] == ' ' and c != last: print(f'  {c}')
        last = c; print(f"  {'  ' if l[0] == ' ' else ''}{n}" + (f"  {', '.join(r)}" if r else ''))
