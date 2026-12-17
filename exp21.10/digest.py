"""exp21.10 - the author's idea: not a map of links but the code itself with everything dropped that is not a name of the project.
A line per definition: its name, then (once each, in order) its parameters and the names other files define; a name defined in
more than 2 files keeps the word before its dot (paymentservice.getpayment), a rarer one goes alone (updatebalance).

  python digest.py sqlfluff | sonar | flink     -> C:/Projects/Data/exp21/<p>/digest.txt, out/<p>.txt
Compared by size, and by plain BM25 over: the whole text; the digest; the digest + comments; + strings; the names of today's map."""
import sys, os, json, re, collections as C
HERE = os.path.dirname(os.path.abspath(__file__)); P = sys.argv[1]; sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, 'C:/Projects/svitovyd'); sys.path.insert(1, os.path.join(HERE, '..', 'exp21')); sys.path.append(os.path.join(HERE, '..', 'exp21.7'))
import svitovyd.indexer as IDX, svitovyd.query as QQ
from bm25 import BM25, split
from tune import sign, first60
CODE = f'C:/Projects/Data/exp20/{P}/repo/'; D = f'C:/Projects/Data/exp21/{P}/'; MAP = D + 'map20_rules4.txt'; E = os.path.join(HERE, '..', 'exp20', P) + '/'; norm = lambda f: f.replace('\\', '/')
DATA = {'.yaml', '.yml', '.json', '.xml', '.html', '.htm', '.toml', '.cfg', '.ini', '.conf', '.env', '.css', '.vue', '.svelte'}      # their quotes hold the content itself
HASH = {'.py', '.sh', '.rb', '.yaml', '.yml', '.toml', '.cfg', '.ini', '.conf', '.env', '.r', '.ps1', '.tf', '.hcl'}; DASH = {'.sql', '.plsql', '.pls', '.pkb', '.pks', '.lua'}
BASE = r'(?P<c>/\*.*?\*/|<!--.*?-->|//[^\n]*%s)|(?P<s>"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\')'; DOC = r'|""".*?"""|\'\'\'.*?\'\'\''
RX = {k: re.compile(BASE % x, re.S) for k, x in (('', ''), ('py', DOC + r'|#[^\n]*'), ('#', r'|#[^\n]*'), ('-', r'|--[^\n]*'))}
def peel(text, ext):
    """the code without comments and strings (line numbers kept), the comments, the strings"""
    com, st = [], []
    def f(m):
        x = m.group()
        if m.group('c'): com.append(x)
        elif ext in DATA: return x
        else: st.append(x[1:-1])
        return ' ' + '\n' * x.count('\n')
    return RX['py' if ext == '.py' else '#' if ext in HASH else '-' if ext in DASH else ''].sub(f, text), com, st
W = re.compile(r'(?:([A-Za-z_]\w*)\s*(?:\.|->|::)\s*)?([A-Za-z_]\w*)'); OWN = {'self', 'this', 'cls', 'super'}
SN = re.compile(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')
def snake(n): return re.sub(r'_+', '_', SN.sub('_', n)).strip('_').lower() or n              # updateBalance, UPDATE_BALANCE, HTTPServer, AL06 -> update_balance, http_server, al06
IMPORT = re.compile(r'\s*(?:import|from|using|package|use|require|include|#\s*include)\b(?!\s*[:=(])')
def imports(code):
    """the code without its import lines, the names they bring (the last word of a path)"""
    out, names, close = [], [], None
    for x in code.split('\n'):
        if not close and not IMPORT.match(x): out.append(x); continue
        names += re.findall(r'\b([A-Za-z_]\w*)\b(?!\s*\.)', x); out.append('')
        if close: close = None if close in x else close; continue
        for a, b in ('()', '{}'):
            if a in x and b not in x.split(a, 1)[1]: close = b
    return '\n'.join(out), names
def digest(code, rel, owners):
    code, brought = imports(code)
    defs = sorted(IDX.extract_definitions(code, 2)[0].items(), key=lambda x: x[1]); at = C.defaultdict(list); [at[l].append(n) for n, l in defs]
    out = []; cur = None
    def start(n, deep=0, i=0): nonlocal cur; cur = [n, {}, deep, i]; out.append(cur)
    def put(x): cur[1].setdefault('.'.join(map(snake, x.split('.'))), x)                                              # as written, once whatever the case
    start('')
    for i, line in enumerate(code.split('\n'), 1):
        own = set(at.get(i, ()))
        for n in at.get(i, ()): start(n, line[:1] in ' \t', i)
        head = re.search(re.escape(at[i][-1]) + r'\s*\(([^)]*)', line) if own else None
        if head: [put(p) for p in re.findall(r'(\w{3,})\s*(?=,|$|:|=)', head.group(1)) if p.lower() not in IDX.STOP_WORDS]
        pos = 0
        while m := W.search(line, pos):
            pos = m.start(2) if m.group(1) else m.end()                                     # a.b.c: a.b, then b.c
            a, b = m.group(1), m.group(2)
            if m.group(1) and pos == m.start(): pos = m.end()
            for x, o in ((b, a),) if a else ((b, None),):
                w = owners.get(x)
                if x in own or len(x) < 4 or not w or x == cur[0] or w == {rel} and not re.match(r'\s*\(', line[m.end():]) or x.lower() in IDX.STOP_WORDS: continue
                cur[1].pop(snake(x), None) if o and len(w) > 2 else None
                put(f'{o}.{x}' if o and len(w) > 2 and o.lower() not in OWN else x)
    used = {w.rsplit('.', 1)[-1] for c in out for w in c[1]}; top = out[0][1]                   # an import none of the methods names stays (trim.py drops the common ones)
    for x in brought:
        if len(x) > 3 and owners.get(x, {rel}) != {rel} and x.lower() not in IDX.STOP_WORDS and snake(x) not in used: top.setdefault(snake(x), x)
    txt = []
    for n, ws, deep, i in out:                                                                 # indented in the code (a method) - indented here
        seen = {w.split('.')[1] for w in ws if '.' in w}; ws = [w for w in ws if w not in seen]
        if n or ws: txt.append('  ' * deep + (f'{snake(n)}:{i} ' if n else '') + ', '.join(ws))
    return '\n'.join(txt)
if __name__ == '__main__':
    d, l = QQ.parse_map(MAP); owners = C.defaultdict(set); [owners[n].add(f) for f, v in d.items() for n in v]
    L = lambda f: [json.loads(x) for x in open(E + f, encoding='utf-8')]; T = L('tests.jsonl')
    SETS = {'title': {x['task']: x['title'] or '' for x in T}, 'title+description': {x['task']: first60(x) for x in T}}
    for n, f in (('general (qwen3.6)', 'generalized_qwen36'), ('general (ministral3b)', 'generalized_syn_ministral3b')):
        if os.path.exists(E + f + '.jsonl'): SETS[n] = {x['task']: first60(x) for x in L(f + '.jsonl')}
    want = {w for Q in SETS.values() for q in Q.values() for w in split(q)}; V = ('whole text', 'digest', 'digest + comments', 'digest + comments + strings', "today's map, names"); B = {}
    for v in V: b = B[v] = BM25({'x': 'x'}, split); b.post = C.defaultdict(list); b.len = {}
    size = C.Counter(); dig = open(D + 'digest.txt', 'w', encoding='utf-8')
    for f in d:
        t = open(CODE + f, encoding='utf-8', errors='ignore').read(); n = norm(f); code, com, st = peel(t, os.path.splitext(f)[1].lower()); g = digest(code, f, owners); com = '\n'.join(com); st = '\n'.join(st)
        dig.write(f'\n{n}\n{g}\n'); size['whole text'] += len(t); size['digest'] += len(g) + len(n) + 2; size['comments'] += len(com)
        names = ' '.join(d[f]) + ' ' + ' '.join(x for r in l.get(f, {}).values() for x in r)
        g = re.sub(r':\d+', '', g)                                                          # line numbers are for people, not for the search
        for v, x in zip(V, (t, g, g + '\n' + com, g + '\n' + com + '\n' + st, names)):
            c = C.Counter(split(n + '\n' + x)); B[v].len[n] = sum(c.values())
            for w in want.intersection(c): B[v].post[w].append((n, c[w]))
    dig.close()
    for b in B.values(): b.N = len(b.len); b.av = sum(b.len.values()) / b.N
    out = open(os.path.join(HERE, 'out', f'{P}.txt'), 'w', encoding='utf-8')
    def say(x=''): print(x, flush=True); print(x, file=out, flush=True)
    m = os.path.getsize(MAP); say(f"# {P}: {len(d)} files\nsize, M characters: whole text {size['whole text'] / 1e6:.1f} | digest {size['digest'] / 1e6:.1f} ({100 * size['digest'] / size['whole text']:.0f} %) | today's map {m / 1e6:.1f} | comments {size['comments'] / 1e6:.1f}")
    have = {norm(f) for f in d}; gj = json.load(open(E + 'gold.json', encoding='utf-8')); gold = {t: set(v['exists']) & have for t, v in gj.items()}; tasks = [x['task'] for x in T if gold.get(x['task'])]; base = None
    say(f'top 10, {len(tasks)} tasks; texts: {" · ".join(SETS)}   (queries with a right file | right files | right files per task against the whole text)')
    for v in V:
        H = {s: [len(gold[t] & set(B[v].find(Q[t], 10))) for t in tasks] for s, Q in SETS.items()}; z = [sum(x) for x in zip(*H.values())]; base = base or z
        a = [sum(map(bool, h)) for h in H.values()]; k = [sum(h) for h in H.values()]; say(f"{v:28} {' · '.join(map(str, a))} = {sum(a)} | {' · '.join(map(str, k))} = {sum(k)}" + ('' if z is base else ' | ' + sign(base, z)))
