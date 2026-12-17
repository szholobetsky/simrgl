"""svitovyd.indexer — scan a project directory and build a language-agnostic map.

Produces a text file listing:
  - defined identifiers (classes, functions, endpoints, tables, …)
  - cross-file references with relationship types (import / call / ref)
  - depth 3, the large map: also the names another file holds only as a bare word (expr),
    variables and function parameters
"""

from __future__ import annotations

import os
import re
import sys

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **_):
        return it

# ── file filtering ─────────────────────────────────────────────────────────────

SCAN_EXTENSIONS = {
    '.py', '.js', '.ts', '.java', '.cs', '.go', '.rs', '.cpp', '.c', '.h',
    '.rb', '.php', '.kt', '.scala', '.swift', '.lua', '.r', '.m',
    '.html', '.htm', '.css', '.jsx', '.tsx', '.vue', '.svelte',
    '.sql', '.plsql', '.pls', '.pkb', '.pks',
    '.yaml', '.yml', '.toml', '.ini', '.env', '.conf', '.cfg', '.tf', '.hcl',
    '.xml', '.json',
    '.sh', '.bat', '.ps1',
}

SKIP_DIRS = {
    '.git', '.svn', '.hg', 'node_modules', '__pycache__', '.pytest_cache',
    '.venv', 'venv', 'env', '.env', 'dist', 'build', 'target', 'out',
    '.gradle', '.idea', '.vscode', '.1bcoder', '.simargl',
}

# ── definition patterns ────────────────────────────────────────────────────────

DEFINE_PATTERNS = [
    r'(?:def|function|func|fn|sub|procedure)\s+(\w+)',
    r'(?:class|interface|type|struct|enum|record)\s+(\w+)\b(?!\s*;)',   # `class X;` only announces X (C++)
    r'CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|VIEW|PROCEDURE|FUNCTION|PACKAGE(?:\s+BODY)?|TRIGGER)\s+(?:\w+\.)?(\w+)',
    r'resource\s+"[^"]+"\s+"(\w+)"',
    r'module\s+"(\w+)"',
    r'(?:id|name)\s*=\s*["\'](\w[\w-]+)["\']',
    r'@(?:app|router|Blueprint|api)\.\w+\s*\(\s*["\']([^"\']+)',
    r'^(\w[\w-]{3,})\s*[:=][^=]',
]

# A function with no keyword before its name (C, C++, Java, C#, JS methods, shell): the brackets say it.
# `word( arguments ) {` at the start of a statement is a definition, `word( arguments );` is a call.
# The lengths are bounded so that a minified file of one long line stays fast.
BODY_RE = re.compile(
    r'^[ \t]*((?:[@A-Za-z_][\w:<>,.*&\[\]?@ \t]{0,200}[ \t*&])?(?:\w{1,80}::){0,5}~?)(\w{1,120})[ \t]*'
    r'\((?:[^;{}()]|\([^;{}()]{0,300}\)){0,2000}\)[^;{}()=]{0,200}\{', re.MULTILINE)
NOT_A_FUNCTION = {
    'if', 'for', 'while', 'switch', 'catch', 'return', 'else', 'elif', 'elseif', 'elsif', 'unless', 'until',
    'foreach', 'when', 'match', 'with', 'using', 'lock', 'fixed', 'synchronized', 'function', 'func', 'sizeof',
    'defined', 'constexpr', 'select', 'loop', 'guard', 'assert', 'throw', 'delete', 'except', 'requires',
}
_STATEMENT_RE = re.compile(r'\b(?:return|else|new|throw|case|if|while|for|switch|await|yield)\b')

# A name defined in at most this many files makes a link to each of them. A name defined in more
# (toString, init, getName) makes no link by itself: only `MyBar.toString` / `myBar->toString`,
# the word before the dot being a name the target file defines.
COMMON_NAME_FILES = 2
_DOT_RE = re.compile(r'\b_*([A-Za-z]\w*)\s*(?:\.|->|::)\s*([A-Za-z_]\w*)')

# Written into the map's first line; a map made by other rules (or another depth) is built anew, not updated.
RULES = 4

VAR_PATTERNS = [r'^(\w+)\s*=\s*[^=\n]']

STOP_WORDS = {
    'true', 'false', 'null', 'none', 'self', 'this', 'return', 'super',
    'import', 'from', 'class', 'function', 'interface', 'struct', 'enum',
    'public', 'private', 'protected', 'static', 'final', 'abstract',
    'void', 'bool', 'int', 'str', 'float', 'list', 'dict', 'tuple',
    'string', 'number', 'object', 'array', 'type', 'with', 'async', 'await',
    'pass', 'break', 'continue', 'raise', 'yield', 'lambda', 'global',
    'args', 'kwargs', 'cls',
    'for', 'not', 'and', 'try', 'del', 'def', 'elif', 'else', 'none',
}

_ASSIGN_RE = re.compile(r'(?<![=!<>])=(?!=)')
_WORD_RE   = re.compile(r'\b([A-Za-z_]\w*)\b')
_IMPORT_KW = re.compile(
    r'\b(import|from|include|require|uses|use|using|load|needs)\b', re.IGNORECASE
)


def classify_ref(name: str, lines) -> str:
    """How a file uses a name; `lines` = its lines holding the word."""
    escaped = re.escape(name)
    call = re.compile(escaped + r'\s*\(')
    ref  = re.compile(r'[\(\[,]\s*' + escaped + r'\s*[\)\],]')
    types: set[str] = set()
    for line in lines:
        if _IMPORT_KW.search(line):
            types.add('import')
        elif call.search(line):
            types.add('call')
        elif ref.search(line):
            types.add('ref')
        else:
            types.add('expr')
    return ','.join(t for t in ('import', 'call', 'ref', 'expr') if t in types) or 'ref'


def collect_files(root: str) -> list[str]:
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith('.')]
        for fname in filenames:
            if fname.startswith('.'):           # .pre-commit-config.yaml ... — no dot path in any tool
                continue
            ext = os.path.splitext(fname)[1].lower()
            if ext not in SCAN_EXTENSIONS:
                continue
            files.append(os.path.join(dirpath, fname))      # every size: a file left out is a hole in the map
    return files


def extract_definitions(text: str, depth: int) -> tuple[dict, dict]:
    def lineno(m):
        return text[:m.start()].count('\n') + 1

    defs: dict[str, int] = {}
    for pat in DEFINE_PATTERNS:
        for m in re.finditer(pat, text, re.IGNORECASE | re.MULTILINE):
            name = m.group(1).strip()
            if len(name) >= 4 and name.lower() not in STOP_WORDS and name not in defs:
                defs[name] = lineno(m)
    for m in BODY_RE.finditer(text):
        name = m.group(2)
        if len(name) >= 4 and name.lower() not in STOP_WORDS and name.lower() not in NOT_A_FUNCTION \
                and name not in defs and not _STATEMENT_RE.search(m.group(1)):
            defs[name] = lineno(m)

    vars_dict: dict[str, int] = {}
    if depth >= 3:
        for pat in VAR_PATTERNS:
            for m in re.finditer(pat, text, re.MULTILINE):
                name = m.group(1).strip()
                if len(name) >= 3 and name.lower() not in STOP_WORDS \
                        and name not in defs and name not in vars_dict:
                    vars_dict[name] = lineno(m)
        for m in re.finditer(r'def\s+\w+\s*\(([^)]*)\)', text, re.IGNORECASE):
            for param in m.group(1).split(','):
                name = re.sub(r'[:\*=\[].*', '', param).strip().lstrip('*')
                if len(name) >= 3 and name.lower() not in STOP_WORDS \
                        and name not in defs and name not in vars_dict:
                    vars_dict[name] = lineno(m)
        for lno, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith('#'):
                continue
            if not _ASSIGN_RE.search(line):
                continue
            for m in _WORD_RE.finditer(line):
                name = m.group(1)
                if len(name) >= 3 and name.lower() not in STOP_WORDS \
                        and name not in defs and name not in vars_dict:
                    vars_dict[name] = lno

    return defs, vars_dict


def link_names(rel: str, text: str, owners: dict[str, set], lower: dict[str, set]) -> dict[str, set]:
    """The files one file is linked with: { target file -> names }. Words only, no types."""
    out: dict[str, set] = {}
    for name in set(_WORD_RE.findall(text)):
        files = owners.get(name)
        if files and len(files) <= COMMON_NAME_FILES and rel not in files:
            for target in files:
                out.setdefault(target, set()).add(name)
    for m in _DOT_RE.finditer(text):
        owner, name = m.group(1).lower(), m.group(2)
        files = owners.get(name)
        if not files or (len(files) <= COMMON_NAME_FILES and rel not in files):
            continue                                        # not ours, or linked above already
        for target in lower.get(owner, ()):
            if target != rel and target in files:
                out.setdefault(target, set()).add(name)
    return out


def _parse_existing_map(text: str) -> tuple[dict, dict]:
    cached_blocks: dict[str, list] = {}
    cached_defs:   dict[str, tuple] = {}
    current_rel   = None
    current_lines: list[str] = []
    current_defs:  dict[str, int] = {}
    current_vars:  dict[str, int] = {}

    def _flush():
        if current_rel:
            cached_blocks[current_rel] = current_lines[:]
            cached_defs[current_rel]   = (dict(current_defs), dict(current_vars))

    for line in text.splitlines():
        if line.startswith('#') or not line.strip():
            continue
        if not line.startswith(' ') and not line.startswith('\t'):
            _flush()
            current_rel   = line.strip()
            current_lines = []
            current_defs  = {}
            current_vars  = {}
        else:
            current_lines.append(line)
            s = line.strip()
            if s.startswith('defines :'):
                for item in s[len('defines :'):].strip().split(','):
                    m = re.match(r'(\w+)\(ln:(\d+)\)', item.strip())
                    if m:
                        current_defs[m.group(1)] = int(m.group(2))
            elif re.match(r'vars\s+:', s):
                for item in re.sub(r'^vars\s+:\s*', '', s).split(','):
                    m = re.match(r'(\w+)\(ln:(\d+)\)', item.strip())
                    if m:
                        current_vars[m.group(1)] = int(m.group(2))
    _flush()
    return cached_blocks, cached_defs


def build_map(root: str, depth: int = 2, map_path: str | None = None) -> str:
    """Scan root and return map as a string.

    If map_path points to an existing map file, unchanged files are reused from cache.
    """
    root  = os.path.abspath(root)
    files = collect_files(root)

    map_mtime     = 0.0
    cached_blocks: dict = {}
    cached_defs:   dict = {}
    if map_path and os.path.exists(map_path):
        map_mtime = os.path.getmtime(map_path)
        try:
            existing = open(map_path, encoding='utf-8', errors='ignore').read()
            if existing.split('\n', 1)[0].endswith(f'depth:{depth}  rules:{RULES}'):
                cached_blocks, cached_defs = _parse_existing_map(existing)
            else:
                print('[svitovyd] the map was made by other rules or another depth: built anew', file=sys.stderr)
        except OSError:
            pass

    file_defs:    dict = {}
    file_content: dict = {}
    skipped = 0

    for fpath in tqdm(files, desc="scanning", unit="file", file=sys.stderr):
        rel = os.path.relpath(fpath, root)
        try:
            fmtime = os.path.getmtime(fpath)
        except OSError:
            continue
        if map_mtime and fmtime <= map_mtime and rel in cached_defs:
            file_defs[rel] = cached_defs[rel]
            skipped += 1
            continue
        try:
            text = open(fpath, encoding='utf-8', errors='ignore').read()
        except OSError:
            continue
        defs, vars_dict    = extract_definitions(text, depth)
        file_defs[rel]     = (defs, vars_dict)
        file_content[rel]  = text

    if skipped:
        changed = len(file_content)
        print(f"[svitovyd] {skipped} unchanged (reused), {changed} changed (re-scanned)",
              file=sys.stderr)

    owners: dict[str, set] = {}                             # name -> the files defining it
    for rel, (defs, _) in file_defs.items():
        for name in defs:
            owners.setdefault(name, set()).add(rel)
    defined = set(owners)
    for rel, (_, vars_dict) in file_defs.items():           # a variable counts only where no definition has its name
        for name in vars_dict:
            if name not in defined:
                owners.setdefault(name, set()).add(rel)
    lower: dict[str, set] = {}                              # myBar -> MyBar: the word before a dot, letter case aside
    for name, files in owners.items():
        if name in defined and len(files) <= COMMON_NAME_FILES:
            lower.setdefault(name.lower(), set()).update(files)

    file_links: dict = {}
    for rel, text in tqdm(file_content.items(), desc="linking", unit="file", file=sys.stderr):
        kinds: dict = {}
        by_target: dict = {}
        linked = link_names(rel, text, owners, lower)
        wanted = set().union(*linked.values()) if linked else set()
        lines_of: dict[str, list] = {}                      # word -> its lines, read once per file
        for line in text.splitlines():
            for word in wanted.intersection(_WORD_RE.findall(line)):
                lines_of.setdefault(word, []).append(line)
        for target, names in linked.items():
            for name in names:
                if name not in kinds:
                    kinds[name] = classify_ref(name, lines_of.get(name, ()))
                if depth < 3 and kinds[name] == 'expr':     # a bare word only: most of a map's size, for depth 3
                    continue
                by_target.setdefault(target, {})[name] = kinds[name]
        file_links[rel] = by_target

    out = [f"# svitovyd map — {root}  depth:{depth}  rules:{RULES}"]
    for rel in sorted(file_defs):
        out.append(f"\n{rel}")
        if rel in file_content:
            defs, vars_dict = file_defs[rel]
            if defs:
                items = ', '.join(
                    f"{n}(ln:{ln})" for n, ln in sorted(defs.items(), key=lambda x: x[1])
                )
                out.append(f"  defines : {items}")
            for target in sorted(file_links.get(rel, {})):
                refs  = file_links[rel][target]
                items = ', '.join(f"{kind}:{n}" for n, kind in sorted(refs.items()))
                out.append(f"  links  → {target} ({items})")
            if vars_dict:
                items = ', '.join(
                    f"{n}(ln:{ln})" for n, ln in sorted(vars_dict.items(), key=lambda x: x[1])
                )
                out.append(f"  vars    : {items}")
        elif rel in cached_blocks:
            out.extend(cached_blocks[rel])

    return '\n'.join(out)
