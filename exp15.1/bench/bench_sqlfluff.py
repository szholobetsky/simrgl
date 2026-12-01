"""A real task: a new sqlfluff rule — identifiers longer than 8 characters.

    python bench_sqlfluff.py <model> [--host openai://localhost:4000] [--agent coder2] [--runs N]

Each run: a fresh local clone of the sqlfluff checkout (the original is never
touched) with its .simargl / .gamayun / .svitovyd indexes, the agent files and the
gate in its .1bcoder, one `/agent <agent> <task>` run by `chat.py --scriptapply`.
PYTHONPATH points at the clone's src, so `python -m sqlfluff` (the agent's /run and
the check) runs the clone, not the editable install of the original.

Checked by running the clone: the rules sqlfluff lists now that it did not before,
and for each new one `sqlfluff lint` on a SQL with long names (must report) and on
one with short names (must not). The diff, the log and the check stay in
runs/<tag>/; one line per run in results/sqlfluff.jsonl.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
CHAT = r"C:\Projects\1bcoder\chat.py"
SOURCE = r"C:\Projects\DAnotation\Ummon\STA-2\sqlfluff"
INDEXES = (".simargl", ".gamayun", ".svitovyd")
WS_ROOT = os.path.join(tempfile.gettempdir(), "exp15_sqlfluff")
OUT = os.path.join(EXP, "results", "sqlfluff.jsonl")

TASK = ("add a new lint rule to sqlfluff that reports identifiers (column, table and function names) "
        "longer than 8 characters. Find how the existing rules are written and registered, write the new "
        "rule the same way, and check it with python -m sqlfluff lint on a small SQL file.")

# --presearch query: the "what" of the task, no project name, no instructions to the agent.
# search_queries.py: the whole task put 1 of 6 needed files in the top 10, this one 4 of 6
# ("sqlfluff" matches every file; "find how… check with lint" pulls in the CLI and the linter)
SEARCH_QUERY = "add a new lint rule that reports identifiers longer than 8 characters"

SCRIPT = """\
/ctx 32768
/param timeout 900
/proc gate on action-required-dev
{presearch}/agent {agent} {task}
"""
# --presearch: the script runs /search_code with the task text before the agent (its
# result goes into the context the agent starts from) — the model searched for one
# word ("sqlfluff") itself; with the task text the search gave base.py, the config,
# config_info.py, rule tests and a near rule

# --agent pi / aider: the same task, the same check, another wrapper. pi: --host is its
# provider name (~/.pi/agent/models.json); aider: --host is the Ollama URL. The model gets
# the context of the 1bcoder runs (32768): pi through an Ollama alias with num_ctx
# (gpt-oss:20b-32k — Ollama's /v1 gives 4096 otherwise), aider through its model settings.
OTHER_WRAPPERS = ("pi", "aider")
AIDER_FLAGS = ["--yes-always", "--no-auto-commits", "--no-show-model-warnings", "--no-check-update",
               "--analytics-disable", "--no-stream", "--no-pretty", "--no-fancy-input", "--no-detect-urls",
               "--encoding", "utf-8"]

LONG_SQL ="SELECT customer_identifier, amount FROM transactions_history\n"
SHORT_SQL = "SELECT cust_id, amount FROM tx\n"
# any code a rule may get (AL06, but pi named its rule L999 — the old style)
CODE_RE = re.compile(r"^([A-Z]+\d+):", re.MULTILINE)


def kill_tree(pid):
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
    else:
        import signal
        os.killpg(os.getpgid(pid), signal.SIGKILL)


def sqlfluff(ws, *args, timeout=300):
    env = dict(os.environ, PYTHONPATH=os.path.join(ws, "src"), PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, "-m", "sqlfluff", *args], cwd=ws, env=env,
                          capture_output=True, text=True, timeout=timeout)


def rule_codes(ws):
    p = sqlfluff(ws, "rules")
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip()[-300:])
    return set(CODE_RE.findall(p.stdout))


def violations(ws, code, sql, tmp):
    path = os.path.join(tmp, "q.sql")
    with open(path, "w", encoding="utf-8") as f:
        f.write(sql)
    p = sqlfluff(ws, "lint", path, "--dialect", "ansi", "--rules", code, "--format", "json")
    try:
        data = json.loads(p.stdout)
        return [v.get("description", "") for f in data for v in f.get("violations", [])]
    except (json.JSONDecodeError, TypeError):
        return "ERR " + (p.stderr or p.stdout).strip()[-200:]


def make_ws(tag, agent):
    ws = os.path.join(WS_ROOT, tag)
    if os.path.exists(ws):
        subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", ws] if os.name == "nt" else ["rm", "-rf", ws])
    os.makedirs(WS_ROOT, exist_ok=True)
    subprocess.run(["git", "clone", "-q", "--local", SOURCE, ws], check=True)
    for d in INDEXES:
        shutil.copytree(os.path.join(SOURCE, d), os.path.join(ws, d))
    os.makedirs(os.path.join(ws, ".1bcoder", "agents"))
    os.makedirs(os.path.join(ws, ".1bcoder", "proc"))
    if agent not in OTHER_WRAPPERS:
        shutil.copyfile(os.path.join(HERE, "agents", agent + ".txt"),
                        os.path.join(ws, ".1bcoder", "agents", agent + ".txt"))
    shutil.copyfile(r"C:\Projects\1bcoder\_bcoder_data\proc\action-required.py",
                    os.path.join(ws, ".1bcoder", "proc", "action-required-dev.py"))
    return ws


def run_one(model, host, agent, n, base_codes, wall=2400, presearch=False):
    tag = f"{model.replace(':', '_').replace('/', '_')}__{agent}{'__presearch' if presearch else ''}__{n}"
    d = os.path.join(EXP, "runs", tag)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    ws = make_ws(tag, agent)
    script = os.path.join(d, "bench.txt")
    with open(script, "w", encoding="utf-8") as f:
        f.write(SCRIPT.format(agent=agent, task=TASK,
                              presearch=f"/search_code {SEARCH_QUERY}\n" if presearch else ""))
    env = dict(os.environ, PYTHONIOENCODING="utf-8", NO_COLOR="1", PYTHONUNBUFFERED="1",
               PYTHONPATH=os.path.join(ws, "src"))
    shell = False
    if agent == "pi":
        cmd = [shutil.which("pi") or "pi", "-p", "-ne", "-nc", "--provider", host, "--model", model,
               "--session-dir", os.path.join(d, "pi-sessions"), TASK]
        env["PI_OFFLINE"] = "1"
        shell = os.name == "nt"                       # pi is a .cmd on Windows
    elif agent == "aider":
        settings = os.path.join(d, "aider-models.yml")
        with open(settings, "w", encoding="utf-8") as f:
            f.write(f"- name: ollama_chat/{model}\n  extra_params:\n    num_ctx: 32768\n")
        cmd = [shutil.which("aider") or "aider", "--model", f"ollama_chat/{model}",
               "--model-settings-file", settings] + AIDER_FLAGS + ["--message", TASK]
        env["OLLAMA_API_BASE"] = host
    else:
        cmd = [sys.executable, CHAT, "--scriptapply", script.replace("\\", "/"), "--host", host, "--model", model]
    t0, status = time.time(), "done"
    with open(os.path.join(d, "log.txt"), "w", encoding="utf-8") as log:
        log.write(f"[bench] host {host} model {model} agent {agent} workspace {ws}\n")
        log.flush()
        p = subprocess.Popen(cmd, cwd=ws, stdout=log, stderr=subprocess.STDOUT, env=env, shell=shell)
        try:
            p.wait(timeout=wall)
        except subprocess.TimeoutExpired:
            kill_tree(p.pid)
            p.wait()
            status = "timeout"
        except BaseException:
            kill_tree(p.pid)
            raise
    secs = int(time.time() - t0)

    r, works = check(ws, d, base_codes)
    logtext = open(os.path.join(d, "log.txt"), encoding="utf-8", errors="replace").read()
    line = {"model": model, "agent": agent, "presearch": presearch, "run": n, "secs": secs, "status": status,
            "turns": len(re.findall(r"── turn \d+/", logtext)),
            "actions": len(re.findall(r"^\[" + re.escape(agent) + r"\] action:", logtext, re.MULTILINE)),
            "rule_works": bool(works), "result": r, "dir": d, "workspace": ws}
    with open(os.path.join(d, "check.json"), "w", encoding="utf-8") as f:
        json.dump(line, f, indent=1, ensure_ascii=False)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"{model} {agent} #{n} {secs}s {status} turns {line['turns']} works {line['rule_works']} "
          f"new {r['new_rules']} changed {len(r['changed'])}", flush=True)


def check(ws, d, base_codes):
    """What changed (new files too, pyproject.toml — rule groups register there) and
    whether every new rule reports long names and stays quiet on short ones."""
    # only paths that exist: one missing pathspec ("docs" — it is docsv) made git add -N do
    # nothing, so new files never reached the diff
    paths = [p for p in ("src", "test", "plugins", "docsv", "pyproject.toml") if os.path.exists(os.path.join(ws, p))]
    subprocess.run(["git", "add", "-A", "-N", "--"] + paths, cwd=ws, capture_output=True)
    diff = subprocess.run(["git", "diff", "--"] + paths, cwd=ws, capture_output=True, text=True,
                          encoding="utf-8", errors="replace").stdout
    with open(os.path.join(d, "diff.patch"), "w", encoding="utf-8") as f:
        f.write(diff)
    changed = subprocess.run(["git", "diff", "--name-status", "--"] + paths, cwd=ws, capture_output=True,
                             text=True).stdout.split("\n")
    r = {"changed": [c for c in changed if c.strip()]}
    try:
        new = sorted(rule_codes(ws) - base_codes)
        r["new_rules"] = new
    except Exception as e:
        r["new_rules"], new = "ERR " + str(e)[-200:], []
    tmp = tempfile.mkdtemp()
    r["lint"] = {c: {"long": violations(ws, c, LONG_SQL, tmp), "short": violations(ws, c, SHORT_SQL, tmp)}
                 for c in new}
    shutil.rmtree(tmp, ignore_errors=True)
    works = [c for c, v in r["lint"].items()
             if isinstance(v["long"], list) and v["long"] and isinstance(v["short"], list) and not v["short"]]
    return r, works


def recheck(tag, base_codes):
    """Check a finished run again (the check had a fault): check.json and the results line."""
    d = os.path.join(EXP, "runs", tag)
    line = json.load(open(os.path.join(d, "check.json"), encoding="utf-8"))
    r, works = check(line["workspace"], d, base_codes)
    line.update(result=r, rule_works=bool(works), rechecked=time.strftime("%Y-%m-%d %H:%M"))
    with open(os.path.join(d, "check.json"), "w", encoding="utf-8") as f:
        json.dump(line, f, indent=1, ensure_ascii=False)
    rows = [json.loads(l) for l in open(OUT, encoding="utf-8")]
    rows = [line if x.get("dir") == line["dir"] else x for x in rows]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    print(f"recheck {tag}: works {line['rule_works']} new {r['new_rules']} changed {r['changed']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--host", default="openai://localhost:4000")
    ap.add_argument("--agent", default="coder2")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--wall", type=int, default=2400, help="seconds for the whole run")
    ap.add_argument("--presearch", action="store_true", help="/search_code <task> before the agent")
    ap.add_argument("--recheck", metavar="TAG", help="only check a finished run again (runs/<TAG>)")
    a = ap.parse_args()
    base_codes = rule_codes(SOURCE)
    print(f"base: {len(base_codes)} rules in {SOURCE}", flush=True)
    if a.recheck:
        recheck(a.recheck, base_codes)
        return
    for n in range(1, a.runs + 1):
        run_one(a.model, a.host, a.agent, n, base_codes, a.wall, a.presearch)


if __name__ == "__main__":
    main()
