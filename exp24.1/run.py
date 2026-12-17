"""exp24.1 - eleven universal prompts "what is the main thing here for the task" (PLAN.md). exp24's 60 texts and the same /tree.
The information goes first, the task and the prompt last: the model reads the tree once, the server keeps it for every next question.
  python run.py <host> <model> [--try]   -> out/<model>.jsonl (resumes; --try: one task kept out of the count, printed)"""
import sys, os, json, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'exp24'))
import importlib.util as u
sp = u.spec_from_file_location('first', os.path.join(HERE, '..', 'exp24', 'run.py')); first = u.module_from_spec(sp); sp.loader.exec_module(first)
PROMPTS = [tuple(p.strip() for p in l.split('|', 1)) for l in open(os.path.join(HERE, 'prompts.txt'), encoding='utf-8') if l.strip() and l[0] != '#']
FRAME = 'Take the points from <information>, do not retell <task>.'       # the same for every prompt; in the trial granite4.1:3b retold the task, with this line too
def ask(host, model, text, prompt):
    return first.chat(host, model, [{'role': 'user', 'content': f'<information source="/tree {first.ROOT}">\n{first.TREE}\n</information>\n\n<task>\n{text}\n</task>\n\n{prompt} {FRAME}'}], 400)
if __name__ == '__main__':
    host, model = sys.argv[1:3]
    if '--try' in sys.argv:
        x = first.tasks()[-3]; print('TASK', x['text'], '\nGOLD', x['gold'])
        for n, p in PROMPTS: r = ask(host, model, x['text'], p); print(f"\n== {n} | read {r['read_s']} s, wrote {r['out']} tokens in {r['write_s']} s\n{r['text'][:600]}", flush=True)
        sys.exit()
    quick = '--quick' in sys.argv                                # the scouting run: 1 prompt, the first 3 tasks in a newcomer's words = 3 questions a model
    if quick: PROMPTS = [p for p in PROMPTS if p[0] == ('main' if '--main' in sys.argv else 'first')]
    os.makedirs(os.path.join(HERE, 'quick'), exist_ok=True); fn = os.path.join(HERE, 'quick' if quick else 'out', re.sub(r'[^\w.-]', '_', model) + '.jsonl'); done = {(x['task'], x['prompt']) for x in map(json.loads, open(fn, encoding='utf-8'))} if os.path.exists(fn) else set()
    for x in ([x for x in first.runs() if x['task'].endswith('n')][:3] if quick else first.runs()):
        for n, p in PROMPTS:
            if (x['task'], n) in done: continue
            r = ask(host, model, x['text'], p)
            with open(fn, 'a', encoding='utf-8') as f: f.write(json.dumps({'task': x['task'], 'prompt': n, 'gold': x['gold'], 'dialect': x['dialect'], **r}, ensure_ascii=False) + '\n')
        print(x['task'], flush=True)
