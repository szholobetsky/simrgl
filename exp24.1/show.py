"""The scouting run as it is: python show.py -> the three tasks, each model's answer and where the needed file stands in it."""
import sys, os, json, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.stdout.reconfigure(encoding='utf-8'); sys.argv = ['x']
__file__ = os.path.join(HERE, '..', 'exp24', 'eval.py'); exec(open(__file__, encoding='utf-8').read().split("cut = paths")[0].replace("'out', 'results.txt'", "'..', 'exp24.1', 'quick', 'results.txt'"))
T = [x for x in runs() if x['task'].endswith('n')][:3]
R = {os.path.basename(f)[:-6]: {x['task']: x for x in map(json.loads, open(f, encoding='utf-8')) if x['prompt'] == 'first'} for f in glob.glob(os.path.join(HERE, '..', 'exp24.1', 'quick', '*.jsonl'))}
for t in T:
    say(f"\n### {t['task']} {t['text']}\nneeded: {t['gold']} | words of the task, 5 files: {words(t['text'], 5)}")
    for m, d in R.items():
        if t['task'] in d:
            x = d[t['task']]; a, v, b = paths(x['text']); say(f"{m} | {'YES' if set(t['gold']) & set(a + v) else 'no'} | {x['total_s']} s | right paths {a} | wrong folder {v} | invented {b}"); say('     ', ' / '.join(x['text'].split('\n'))[:330])
