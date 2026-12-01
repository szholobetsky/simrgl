"""Paste each model's rule as it is — does it work?

    python paste_check.py

For every answer in runs/<model>/answer_rule.md: the first Python block that defines a rule
class goes, unchanged, into a fresh local clone of sqlfluff as src/sqlfluff/rules/aliasing/
<CODE>.py; the person's part is done for it (the import and the list entry in the group's
get_rules(); the rule's own config keywords set to 8 in a .sqlfluff beside the test SQL). Then
the clone runs `sqlfluff rules` and `sqlfluff lint --rules <CODE>` on long and short names —
the check exp15.1 used for pi's rule. Results: results/paste_check.jsonl.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
SOURCE = r"C:\Projects\DAnotation\Ummon\STA-2\sqlfluff"
WS_ROOT = os.path.join(tempfile.gettempdir(), "exp15_2_paste")
LONG_SQL = "SELECT customer_identifier, amount FROM transactions_history\n"
SHORT_SQL = "SELECT cust_id, amount FROM tx\n"


def rule_block(text):
    for b in re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S):
        if re.search(r"class\s+Rule_\w+\s*\(", b):
            return textwrap.dedent(b)
    return None


def sqlfluff(ws, cwd, *args):
    env = dict(os.environ, PYTHONPATH=os.path.join(ws, "src"), PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, "-m", "sqlfluff", *args], cwd=cwd, env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=300)


_IMPORTS = {   # what a person adds by hand when a pasted rule names it without importing it
    "SegmentSeekerCrawler": "from sqlfluff.core.rules.crawlers import SegmentSeekerCrawler",
    "RuleContext": "from sqlfluff.core.rules import RuleContext",
    "LintResult": "from sqlfluff.core.rules import LintResult",
    "BaseRule": "from sqlfluff.core.rules import BaseRule",
    "Optional": "from typing import Optional",
    "FunctionalContext": "from sqlfluff.utils.functional import FunctionalContext",
}


def helped(code):
    """Level 2: the imports the rule uses and forgot, added at the top."""
    add = [imp for name, imp in _IMPORTS.items()
           if re.search(r"\b%s\b" % name, code) and not re.search(r"import[^\n]*\b%s\b" % name, code)]
    return ("\n".join(add) + "\n" + code) if add else code, add


def check(model_dir, level=1):
    model = os.path.basename(model_dir)
    text = open(os.path.join(model_dir, "answer_rule.md"), encoding="utf-8", errors="replace").read()
    code = rule_block(text)
    r = {"model": model, "level": level, "has_rule_code": bool(code)}
    if code and level == 2:
        code, r["added_imports"] = helped(code)
    if not code:
        return r
    try:
        compile(code, "<rule>", "exec")
        r["compiles"] = True
    except SyntaxError as e:
        r["compiles"], r["error"] = False, f"SyntaxError: {e.msg} (line {e.lineno})"
        return r
    cls = re.search(r"class\s+(Rule_(\w+))\s*\(", code)
    r["class"], r["code"] = cls.group(1), cls.group(2)
    keywords = re.findall(r"[\"'](\w+)[\"']", (re.search(r"config_keywords\s*=\s*\[([^\]]*)\]", code) or [None, ""])[1])
    name = (re.search(r"^\s*name\s*=\s*[\"']([\w.]+)[\"']", code, re.M) or [None, ""])[1]
    ws = os.path.join(WS_ROOT, f"{model}__level{level}")
    if os.path.exists(ws):
        subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", ws] if os.name == "nt" else ["rm", "-rf", ws])
    os.makedirs(WS_ROOT, exist_ok=True)
    subprocess.run(["git", "clone", "-q", "--local", SOURCE, ws], check=True)
    group = os.path.join(ws, "src", "sqlfluff", "rules", "aliasing")
    with open(os.path.join(group, f"{r['code']}.py"), "w", encoding="utf-8") as f:
        f.write(code)
    init = os.path.join(group, "__init__.py")
    s = open(init, encoding="utf-8").read()
    s = s.replace("    from sqlfluff.rules.aliasing.AL10 import Rule_AL10\n",
                  "    from sqlfluff.rules.aliasing.AL10 import Rule_AL10\n"
                  f"    from sqlfluff.rules.aliasing.{r['code']} import {r['class']}\n")
    s = s.replace("        Rule_AL10,\n", f"        Rule_AL10,\n        {r['class']},\n")
    if level == 2:   # the rule's config keywords described in the group's config_info, as sqlfluff wants
        for k in keywords:
            if f'"{k}"' not in s:
                s = s.replace('    """Get additional rule config validations and descriptions."""\n    return {\n',
                              '    """Get additional rule config validations and descriptions."""\n    return {\n'
                              f'        "{k}": {{"validation": range(1000), "definition": "{k}."}},\n', 1)
    open(init, "w", encoding="utf-8").write(s)
    tmp = tempfile.mkdtemp()
    if keywords and name:
        with open(os.path.join(tmp, ".sqlfluff"), "w", encoding="utf-8") as f:
            f.write(f"[sqlfluff:rules:{name}]\n" + "".join(f"{k} = 8\n" for k in keywords))
    rules = sqlfluff(ws, tmp, "rules")
    r["loads"] = rules.returncode == 0 and bool(re.search(r"^%s:" % re.escape(r["code"]), rules.stdout, re.M))
    if not r["loads"]:
        r["error"] = (rules.stderr or rules.stdout).strip()[-300:]
    else:
        for label, sql in (("long", LONG_SQL), ("short", SHORT_SQL)):
            path = os.path.join(tmp, f"{label}.sql")
            open(path, "w", encoding="utf-8").write(sql)
            p = sqlfluff(ws, tmp, "lint", path, "--dialect", "ansi", "--rules", r["code"], "--format", "json")
            try:
                r[label] = [v.get("description", "") for f in json.loads(p.stdout) for v in f.get("violations", [])]
            except (ValueError, TypeError):
                r[label] = "ERR " + (p.stderr or p.stdout).strip()[-200:]
        r["works"] = isinstance(r.get("long"), list) and bool(r["long"]) and isinstance(r.get("short"), list) \
            and not r["short"]
    shutil.rmtree(tmp, ignore_errors=True)
    return r


def main():
    out = os.path.join(EXP, "results", "paste_check.jsonl")
    open(out, "w").close()
    for level in (1, 2):
        for d in sorted(os.listdir(os.path.join(EXP, "runs"))):
            r = check(os.path.join(EXP, "runs", d), level)
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"L{level} {d:16} code={r.get('has_rule_code')} compiles={r.get('compiles')} "
                  f"loads={r.get('loads')} works={r.get('works')}  long={str(r.get('long'))[:90]}  "
                  f"short={str(r.get('short'))[:60]}  {r.get('error', '')[-160:]}", flush=True)


if __name__ == "__main__":
    main()
