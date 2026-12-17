"""exp24 - can a small model choose the main thing? (concepts/TWO_STEP_PROCESSING.md, §9, first experiment)

A task and the output of /tree (src/sqlfluff at the commit before the task set, as 1bcoder prints it). Three calls:
  direct   task + tree            -> name up to 5 files to change (one step)
  rewrite  task + tree            -> the tree rewritten for the task: only the needed lines, copied
  second   task + the rewritten   -> name up to 5 files to change (two steps)
  python run.py <host> <model> [--dev]     -> out/<model>.jsonl (resumes; --dev: the 5 oldest tasks, out/dev_<model>.jsonl)"""
import sys, os, json, re, time, sqlite3, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.stdout.reconfigure(encoding='utf-8')
CODE = 'C:/Projects/Data/exp21/sqlfluff/code'; ROOT = 'src/sqlfluff'
def tree():
    """As 1bcoder's /tree src/sqlfluff -d 6."""
    out, files = [ROOT + '/'], []
    def walk(d, pre):
        es = sorted(os.listdir(d)); ds = [e for e in es if os.path.isdir(d + '/' + e) and e != '__pycache__']; fs = [e for e in es if os.path.isfile(d + '/' + e)]
        ch = [(e, 1) for e in ds] + [(e, 0) for e in fs]
        for i, (e, isd) in enumerate(ch):
            last = i == len(ch) - 1; out.append(pre + ('└── ' if last else '├── ') + e + ('/' if isd else ''))
            if isd: walk(d + '/' + e, pre + ('    ' if last else '│   '))
            else: files.append((d + '/' + e)[len(CODE) + 1:])
    walk(CODE + '/' + ROOT, ''); return '\n'.join(out), files
TREE, FILES = tree()
def tasks():
    db = sqlite3.connect('file:C:/Projects/Data/sqlfluff.db?mode=ro', uri=True)
    tab = 'TASK' if db.execute("select 1 from sqlite_master where name='TASK'").fetchone() else 'TASKS'
    desc = {str(n): d or '' for n, d in db.execute(f'select NAME, DESCRIPTION from "{tab}"')}
    out = []
    for l in open(os.path.join(HERE, '..', 'exp16.5', 'tasks.jsonl'), encoding='utf-8'):
        x = json.loads(l); g = [f for f in x['gold'] if f in set(FILES)]
        if g and len(g) <= 10: out.append({'task': x['task'], 'text': x['title'] + '\n' + ' '.join(re.sub(r'<!--.*?-->', ' ', desc.get(x['task'], ''), flags=re.S).split()[:80]), 'gold': g})
    return out                                                  # newest first
def runs():
    """The tasks counted: every one that changes no dialect file (19) and the 11 newest that do; each in the developers' words and a newcomer's."""
    T = tasks()[:-5]; d = [x for x in T if any('/dialects/dialect_' in f for f in x['gold'])]; o = [x for x in T if x not in d]
    P = {str(y['task']): y['query'] for y in map(json.loads, open(os.path.join(HERE, '..', 'exp16.5', 'tasks_paraphrased.jsonl'), encoding='utf-8'))}
    d = d[:11]; mix = [x for k in range(len(o)) for x in (o[k:k + 1] + d[k:k + 1])]             # the kinds in turn, each task once
    return [{**x, 'task': x['task'] + s, 'text': t, 'dialect': x in d} for x in mix for s, t in (('', x['text']), ('n', P[x['task']]))]
ASK = 'Which files of this listing must be changed for the task? Answer with at most 5 file paths, the most likely first, one per line, full paths beginning with src/sqlfluff/. Nothing else.'
REWRITE = ('You will not see this listing again. Rewrite it for yourself, so that you can do the task from your copy alone: keep the files and folders '
           'this task may need, copied word for word with their full path, one per line, and leave out all the others. At most 30 lines. Nothing else.')
def chat(host, model, msgs, n):
    n += 3000 if 'gpt-oss' in model or 'lfm2.5' in model else 0                      # it cannot be told not to think
    body = {'model': model, 'messages': msgs, 'stream': False, 'think': False, 'keep_alive': '15m', 'options': {'temperature': 0, 'num_ctx': 8192, 'num_predict': n, 'seed': 1}}
    for k in range(2):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(f'http://{host}:11434/api/chat', json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=1500)); break
        except urllib.error.HTTPError as e:
            m = e.read().decode(errors='ignore')
            if k or 'think' not in m: raise RuntimeError(m)
            body.pop('think')
    ns = lambda k: round(r.get(k, 0) / 1e9, 1)
    return {'text': r['message']['content'], 'in': r.get('prompt_eval_count'), 'out': r.get('eval_count'), 'read_s': ns('prompt_eval_duration'), 'write_s': ns('eval_duration'), 'total_s': ns('total_duration')}
if __name__ == '__main__':
    host, model = sys.argv[1:3]; dev = '--dev' in sys.argv; T = tasks()[-5:] if dev else runs()
    fn = os.path.join(HERE, 'out', ('dev_' if dev else '') + re.sub(r'[^\w.-]', '_', model) + '.jsonl')
    done = {json.loads(l)['task'] for l in open(fn, encoding='utf-8')} if os.path.exists(fn) else set(); print(model, len(T), 'tasks,', len(FILES), 'files, tree', len(TREE), 'characters', flush=True)
    for x in T:
        if x['task'] in done: continue
        head = [{'role': 'user', 'content': 'Task:\n' + x['text']}]; seen = lambda t: {'role': 'user', 'content': f'[tool result: /tree {ROOT}]\n{t}'}
        a = chat(host, model, head + [seen(TREE), {'role': 'user', 'content': ASK}], 300)
        b = chat(host, model, head + [seen(TREE), {'role': 'user', 'content': REWRITE}], 1200)
        c = chat(host, model, head + [seen(b['text']), {'role': 'user', 'content': ASK}], 300)
        with open(fn, 'a', encoding='utf-8') as f: f.write(json.dumps({**x, 'direct': a, 'rewrite': b, 'second': c}, ensure_ascii=False) + '\n')
        print(x['task'], a['in'], 'tokens |', a['total_s'], b['total_s'], c['total_s'], 's', flush=True)
