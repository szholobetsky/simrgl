"""The scouting run as it is: python show.py -> the three tasks, each model's answer and where the needed file stands in it."""
import sys, os, json, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.stdout.reconfigure(encoding='utf-8'); sys.argv = ['x']
__file__ = os.path.join(HERE, '..', 'exp24', 'eval.py'); exec(open(__file__, encoding='utf-8').read().split("cut = paths")[0].replace("'out', 'results_main.txt'", "'..', 'exp24.1', 'quick', 'results.txt'"))
T = [x for x in runs() if x['task'].endswith('n')][:3]
R = {os.path.basename(f)[:-6]: {x['task']: x for x in map(json.loads, open(f, encoding='utf-8')) if x['prompt'] == 'main'} for f in glob.glob(os.path.join(HERE, '..', 'exp24.1', 'quick', '*.jsonl'))}
for t in T:
    say(f"\n### {t['task']} {t['text']}\nneeded: {t['gold']} | words of the task, 5 files: {words(t['text'], 5)}")
    for m, d in R.items():
        if t['task'] in d:
            x = d[t['task']]; a, v, b = paths(x['text']); say(f"{m} | {'YES' if set(t['gold']) & set(a + v) else 'no'} | {x['total_s']} s | right paths {a} | wrong folder {v} | invented {b}"); say('     ', ' / '.join(x['text'].split('\n'))[:330])
print('\nmodel | question | needed file in: LT09, mysql, reindent | place of it / files named')
F = {os.path.basename(f)[:-6]: [json.loads(l) for l in open(f, encoding='utf-8')] for f in glob.glob(os.path.join(HERE, '..', 'exp24.1', 'quick', '*.jsonl'))}
for m, v in sorted(F.items()):
    for p in ('first', 'main'):
        o = []
        for t in T:
            x = next((x for x in v if x['task'] == t['task'] and x['prompt'] == p), None)
            if not x: o.append('...'); continue
            txt = x['text'].split('</think>')[-1]; a, w, b = paths(txt); al = a + [f for f in w if f not in a]; pos = sorted(al, key=lambda f: txt.find(f.rsplit('/', 1)[1])); g = [i + 1 for i, f in enumerate(pos) if f in t['gold']]
            o.append(f"{'YES ' + str(g[0]) if g else 'no'}/{len(pos)}")
        say(m, '|', p, '|', ' | '.join(o))
