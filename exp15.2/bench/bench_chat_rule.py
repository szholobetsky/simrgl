"""Small models in chat, no agent, no edits: given the files, can they say how to add the rule?

    python bench_chat_rule.py <model> [<model> ...] [--host http://localhost:11434]

One 1bcoder script a model, in the sqlfluff copy (read only; the answers are saved in
runs/<model>/):
  1. /tree . -d 1 ctx — "What is this program and what does it do?"
  2. /read the four files a new rule needs (the near rule AL06, the registration of its group,
     its section of default_config.cfg, its test cases) — "how do I add a rule that reports
     identifiers longer than 8 characters?"
Checked by a checklist over the answer (and whether its rule code compiles); the answers stay
for a person to read.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
CHAT = r"C:\Projects\1bcoder\chat.py"
WS = os.environ.get("SQLFLUFF_WS", os.path.join(os.environ.get("TEMP", "."), "claude", "C--Projects-simrgl",
                                                "c04cd08c-c41d-4a95-aa4c-9156265e40bf", "scratchpad", "sqlfluff_base"))

Q_PROGRAM = "What is this program and what does it do? Answer in 3-5 sentences."
Q_RULE = ("Using these files as an example: how do I add a new rule to this project that reports identifiers "
          "(the names of tables, columns, aliases and functions written in the SQL) longer than 8 characters? "
          "Write the code of the new rule file, say in which file and how to register it, what to add to the "
          "configuration, and give a test case.")

FILES = ["src/sqlfluff/rules/aliasing/AL06.py", "src/sqlfluff/rules/aliasing/__init__.py",
         "src/sqlfluff/core/default_config.cfg 423-441", "test/fixtures/rules/std_rule_cases/AL06.yml"]

SCRIPT = """\
/ctx 8192
/param num_ctx 8192
/param think false
/param num_predict 2000
/tree . -d 1 ctx
{q_program}
/save {out}/answer_program.md
{reads}
{q_rule}
/save {out}/answer_rule.md
"""

# what a right answer holds: name -> pattern (case-insensitive)
PROGRAM_CHECK = {"sql": r"\bsql\b", "lint / format": r"lint|format|style"}
RULE_CHECK = {
    "BaseRule": r"\bBaseRule\b",
    "_eval": r"\b_eval\b",
    "LintResult": r"\bLintResult\b",
    "crawler": r"crawl_behaviour|SegmentSeekerCrawler",
    "length > 8": r"len\(.{0,40}\)\s*>\s*(?:8|self\.\w+)|>\s*8\b",
    "register: get_rules / __init__": r"get_rules|__init__\.py",
    "config section": r"\[sqlfluff:rules:|default_config",
    "test yml": r"test_(?:fail|pass)|fail_str|pass_str|\.yml",
}


def code_compiles(text):
    """The answer's first python block that defines a rule class: does it compile?"""
    for block in re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S):
        if "class " in block and "Rule" in block:
            try:
                compile(block, "<rule>", "exec")
                return True
            except SyntaxError:
                return False
    return None


def run(model, host):
    out = os.path.join(EXP, "runs", model.replace(":", "_").replace("/", "_"))
    os.makedirs(out, exist_ok=True)
    for f in ("answer_program.md", "answer_rule.md"):
        if os.path.exists(os.path.join(out, f)):
            os.remove(os.path.join(out, f))
    script = os.path.join(out, "script.txt")
    with open(script, "w", encoding="utf-8") as f:
        f.write(SCRIPT.format(q_program=Q_PROGRAM, q_rule=Q_RULE, out=out.replace("\\", "/"),
                              reads="\n".join(f"/read {p}" for p in FILES)))
    env = dict(os.environ, PYTHONIOENCODING="utf-8", NO_COLOR="1", PYTHONUNBUFFERED="1")
    t0 = time.time()
    with open(os.path.join(out, "log.txt"), "w", encoding="utf-8") as log:
        log.write(f"[bench] host {host} model {model}\n")
        log.flush()
        try:
            subprocess.run([sys.executable, CHAT, "--scriptapply", script.replace("\\", "/"), "--host", host,
                            "--model", model], cwd=WS, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=3600)
            status = "done"
        except subprocess.TimeoutExpired:
            status = "timeout"
    secs = int(time.time() - t0)
    read = lambda f: open(os.path.join(out, f), encoding="utf-8", errors="replace").read() \
        if os.path.exists(os.path.join(out, f)) else ""
    prog, rule = read("answer_program.md"), read("answer_rule.md")
    r = {"model": model, "secs": secs, "status": status,
         "program": {k: bool(re.search(p, prog, re.I)) for k, p in PROGRAM_CHECK.items()},
         "rule": {k: bool(re.search(p, rule, re.I | re.S)) for k, p in RULE_CHECK.items()},
         "rule_code_compiles": code_compiles(rule), "rule_chars": len(rule)}
    with open(os.path.join(EXP, "results", "chat_rule.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(r) + "\n")
    print(f"{model:22} {secs:4}s program {sum(r['program'].values())}/{len(PROGRAM_CHECK)} "
          f"rule {sum(r['rule'].values())}/{len(RULE_CHECK)} compiles {r['rule_code_compiles']}  "
          f"missing: {[k for k, v in r['rule'].items() if not v]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--host", default="http://localhost:11434")
    a = ap.parse_args()
    for m in a.models:
        run(m, a.host)
        try:
            import urllib.request
            urllib.request.urlopen(urllib.request.Request(
                a.host + "/api/generate", json.dumps({"model": m, "keep_alive": 0}).encode(),
                {"Content-Type": "application/json"}), timeout=60).read()
        except Exception:
            pass


if __name__ == "__main__":
    main()
