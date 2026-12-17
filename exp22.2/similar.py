"""exp22.2 - where will a task create files? Ask the most similar PAST TASKS which files they created (the author's idea of exp13.2 taken further).
  python similar.py    -> out/results.txt, out/neighbours.jsonl (kept: a second run does not ask again)

Written down before the run (2026-12-17). Data as exp22.1: the newer tasks of three projects x 3 texts, everything learned from the past only.
  similar (simargl)  the 30 nearest past tasks by meaning (granite); each gives its similarity, split evenly among the folders it created files
                     in (so that one mass move does not outvote the rest); only folders that exist now; the 2 heaviest are proposed
  similar (bm25)     the same, neighbours by words (boyan's tasks.db)
  rules              exp22.1's proposals from magura's first 10 files
  same: ever / last  always the two folders most past tasks created files in: the whole past / its last 500 creating tasks
Main question, the developers' text, similar (simargl): on SonarQube and Flink together, more tasks with an exactly right folder than the rules AND
than the better of the two 'same', p < 0.05 (sign test on tasks). Only then a block in magura. Everything else is a look:
the module (as in exp22.1/near.py), k = 10 neighbours, and whether the share of creating neighbours tells the tasks that will create (AUC)."""
import sys, os, json, posixpath, sqlite3
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, '..', 'exp21.7'), 'C:/Projects/boyan', 'C:/Projects/simargl']
from tune import sign
from boyan.gaps import _history
from boyan import neighbours as N
from mokosh.schema import tables
out = open(os.path.join(HERE, 'out', 'results.txt'), 'w', encoding='utf-8'); up = posixpath.dirname
def say(x): print(x, flush=True); print(x, file=out, flush=True)
def module(d):
    q = d.split('/')
    for i, x in enumerate(q):
        if x in ('src', 'test', 'tests') and i: return '/'.join(q[:i])
    return '/'.join(q[:2])
def auc(a, b): return sum((x > y) + .5 * (x == y) for x in a for y in b) / (len(a) * len(b)) if a and b else 0
L = lambda f: [json.loads(x) for x in open(f, encoding='utf-8')]
keep = os.path.join(HERE, 'out', 'neighbours.jsonl'); near = {(r['p'], r['set'], r['task']): r for r in L(keep)} if os.path.exists(keep) else {}; kf = open(keep, 'a', encoding='utf-8')
old = {(r['project'], r['set'], r['task']): r for r in L(os.path.join(HERE, '..', 'exp22.1', 'out', 'rows.jsonl')) if r['anchors'] == 'magura'}
WAYS = ('similar (simargl)', 'similar (bm25)', 'similar (simargl), k 10', 'rules', 'same: ever', 'same: last'); pool = defaultdict(dict)
for p in ('sqlfluff', 'sonar', 'flink'):
    D = f'C:/Projects/Data/exp20/{p}/'; H = _history(D + 'repo'); con = sqlite3.connect(D + 'past.db'); _, c = tables(con); A = defaultdict(set); when = {}
    for sha, t, d in con.execute(f"SELECT DISTINCT SHA, TASK_NAME, CMT_DATE FROM {c} WHERE TASK_NAME IS NOT NULL AND TASK_NAME <> ''"):
        if sha in H: A[str(t)] |= H[sha]['A']; when[str(t)] = max(when.get(str(t), ''), str(d))
    isdir = {}; ok = lambda d: isdir.setdefault(d, os.path.isdir(D + 'repo/' + d))
    F = {t: {up(f) for f in v if ok(up(f))} for t, v in A.items()}; F = {t: v for t, v in F.items() if v}
    order = sorted(F, key=lambda t: when[t]); same = {'same: ever': [d for d, _ in Counter(d for t in F for d in F[t]).most_common(2)], 'same: last': [d for d, _ in Counter(d for t in order[-500:] for d in F[t]).most_common(2)]}
    say(f"\n### {p}: {len(when)} past tasks, {len(F)} of them created files in folders that still exist; always the same: {same['same: ever']}, lately {same['same: last']}")
    R = L(os.path.join(HERE, '..', 'exp21.8', 'out', f'{p}_magura.jsonl'))
    def vote(nb):
        s = defaultdict(float)
        for t, w in nb:
            for d in F.get(t, ()): s[d] += w / len(F[t])
        return sorted(s, key=lambda d: (-s[d], d))[:2]
    for s in dict.fromkeys(r['set'] for r in R):
        S = {w: defaultdict(list) for w in WAYS}; gate = {True: [], False: []}; n = 0
        for r in R:
            if r['set'] != s: continue
            k = (p, s, r['task'])
            if k not in near:
                near[k] = dict(p=p, set=s, task=r['task'], simargl=N.simargl(D + 'simargl', 'default', r['query'], 30), bm25=N.bm25(D + 'boyan/tasks.db', r['query'], 30)); kf.write(json.dumps(near[k]) + '\n'); kf.flush()
            nb = near[k]; assert all(t != r['task'] for t, _ in nb['simargl'] + nb['bm25']); new = old[k]['created']; gate[bool(new)].append(sum(t in F for t, _ in nb['simargl']) / 30)
            if not new: continue
            n += len(new); P = dict(zip(WAYS, (vote(nb['simargl']), vote(nb['bm25']), vote(nb['simargl'][:10]), [x[0] for x in old[k]['proposed']], *same.values())))
            for w, f in P.items():
                S[w]['files'].append(sum(up(x) in f for x in new)); S[w]['hit'].append(int(S[w]['files'][-1] > 0)); S[w]['mod'].append(sum(any(module(d) == module(up(x)) for d in f) for x in new) / len(new)); S[w]['right'].append(sum(any(up(x) == d for x in new) for d in f)); S[w]['shown'].append(len(f))
        T = len(S['rules']['hit']); say(f'{s}: {T} tasks create {n} files; share of creating neighbours tells them from the {len(gate[False])} others: AUC {auc(gate[True], gate[False]):.2f}')
        for w, v in S.items():
            pool[s if s == 'title+description' else 'paraphrases', w].setdefault('big' if p != 'sqlfluff' else 'sqlfluff', []).extend(v['hit']); pool[s if s == 'title+description' else 'paraphrases', w].setdefault('m ' + ('big' if p != 'sqlfluff' else 'sqlfluff'), []).extend(v['mod'])
            say(f"  {w:24} tasks with the right folder {sum(v['hit']):3}/{T} | files in a proposed folder {sum(v['files']):3} ({sum(v['files']) / n:.0%}) | folders right {sum(v['right'])}/{sum(v['shown'])} | module, per task {sum(v['mod']) / T:.0%}")
for g in ('big', 'sqlfluff'):
    say(f"\n### {'SonarQube + Flink' if g == 'big' else 'sqlfluff'}, tasks (sign test)")
    for s in ('title+description', 'paraphrases'):
        for x in WAYS[:2]:
            for y in WAYS[3:]: a, b = pool[s, y], pool[s, x]; say(f"{s:18} {y} -> {x}: right folder {sum(a[g])} -> {sum(b[g])} of {len(a[g])}, {sign(a[g], b[g])} | module {sign(a['m ' + g], b['m ' + g])}")
