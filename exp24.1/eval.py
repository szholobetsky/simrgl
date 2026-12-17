"""exp24.1 - count it (PLAN.md).  python eval.py -> out/results.txt"""
import os, re, sys, json, glob, io, contextlib
HERE = os.path.dirname(os.path.abspath(__file__)); E24 = os.path.join(HERE, '..', 'exp24')
src = open(os.path.join(E24, 'eval.py'), encoding='utf-8').read().split("cut = paths")[0].replace("'out', 'results.txt'", "'..', 'exp24.1', 'out', 'results.txt'")
__file__ = os.path.join(E24, 'eval.py'); exec(src)                       # paths(), words(), sign(), say(), FILES, runs()
HERE = os.path.join(E24, '..', 'exp24.1'); NAMES = [l.split('|')[0].strip() for l in open(os.path.join(HERE, 'prompts.txt'), encoding='utf-8') if l.strip() and l[0] != '#']
T = {x['task']: x for x in runs()}; half = {}; n = [0, 0]
for t, x in T.items():
    b = t.rstrip('n')
    if b not in half: half[b] = n[x['dialect']] % 2; n[x['dialect']] += 1
A = [t for t in T if half[t.rstrip('n')] == 0]; B = [t for t in T if t not in A]; R = {}
for fn in sorted(glob.glob(os.path.join(HERE, 'out', '*.jsonl'))):
    for l in open(fn, encoding='utf-8'):
        x = json.loads(l); g = set(x['gold']); a, m, b = paths(x['text']); top = [f for f in dict.fromkeys(a + m)][:5]
        place = any(re.search(r'(?<![\w/])(?:src/sqlfluff/|sqlfluff/)?' + re.escape(f[len(ROOT) + 1:].rsplit('/', 1)[0]) + r'(?![\w])', x['text']) for f in g if '/' in f[len(ROOT) + 1:])
        R.setdefault(os.path.basename(fn)[:-6], {}).setdefault(x['prompt'], {})[x['task']] = {'file': bool(g & set(top)), 'place': place or bool(g & set(top)), 'bad': len(b), 'all': len(a) + len(m) + len(b), 'out': x['out'], 's': x['total_s']}
R = {m: d for m, d in R.items() if set(d) == set(NAMES)}; small = [m for m in R if not re.search('35b|20b|26b|30b|24b', m)]; ready = {m: [t for t in T if all(t in R[m][p] for p in NAMES)] for m in R}
say(f'{len(T)} texts; words of the task, 5 files: {sum(bool(set(x["gold"]) & set(words(x["text"], 5))) for x in T.values())}; newcomer {sum(bool(set(T[t]["gold"]) & set(words(T[t]["text"], 5))) for t in T if t.endswith("n"))} of {len(T) // 2}')
for what in ('file', 'place'):
    say(f'\na needed {what} named, texts\nmodel (texts) | ' + ' | '.join(NAMES))
    for m in R: say(f"{m} ({len(ready[m])}) | " + ' | '.join(str(sum(R[m][p][t][what] for t in ready[m])) for p in NAMES))
say('\nby prompt, small models: a needed file, first half | second half | newcomer, both | invented names | tokens written | seconds'); S = {}
for p in NAMES:
    c = [(t, R[m][p][t]) for m in small for t in ready[m]]; S[p] = sum(v['file'] for t, v in c if t in A)
    if c: say(f"{p} | {S[p]} | {sum(v['file'] for t, v in c if t in B)} | {sum(v['file'] for t, v in c if t.endswith('n'))} | {sum(v['bad'] for _, v in c) / max(1, sum(v['all'] for _, v in c)):.0%} | {sum(v['out'] for _, v in c) / len(c):.0f} | {sum(v['s'] for _, v in c) / len(c):.1f}")
best = max(NAMES, key=lambda p: S[p]); per = lambda p, ts: [sum(R[m][p][t]['file'] for m in small if t in ready[m]) for t in ts]
if small: say(f"\nchosen on the first half: {best}; on the second against main: {sum(per('main', B))} -> {sum(per(best, B))} | {sign(per('main', B), per(best, B))}")
old = {}
for m in small:
    fn = os.path.join(E24, 'out', m + '.jsonl')
    if os.path.exists(fn):
        for l in open(fn, encoding='utf-8'): x = json.loads(l); a, v, b = paths(x['second']['text']); old[m, x['task']] = bool(set(x['gold']) & set((a + v)[:5]))
ts = list(T); o = [sum(old[m, t] for m in small if (m, t) in old and t in ready[m]) for t in ts]; w = [sum(R[m]['main'][t]['file'] for m in small if (m, t) in old and t in ready[m]) for t in ts]
say(f'exp24 two steps -> main here: {sum(o)} -> {sum(w)} | {sign(o, w)}')
for m in R: say(f"{m}, newcomer, second half: {best} {sum(R[m][best][t]['file'] for t in B if t.endswith('n') and t in ready[m])}, words {sum(bool(set(T[t]['gold']) & set(words(T[t]['text'], 5))) for t in B if t.endswith('n') and t in ready[m])} of {sum(t.endswith('n') and t in ready[m] for t in B)}")
