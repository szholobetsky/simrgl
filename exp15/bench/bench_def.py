"""Headless 1bcoder bench: an agent fixes and extends calc.py in four steps.

    python bench_def.py <model> [<model> ...] [--agents codex,codexold] [--runs N]

Each run: a fresh folder with calc.py = EXAMPLES/calc/original.py, the agent
files in its .1bcoder/agents, the script below run by `chat.py --scriptapply`.
The final folder is checked by running its code; the log stays next to it.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CHAT = r"C:\Projects\1bcoder\chat.py"
ORIGINAL = r"C:\Projects\EXAMPLES\calc\original.py"
# one Ollama for the whole queue (queue.py sets both); results file per phase
HOST = os.environ.get("BENCH_HOST", "http://192.168.0.229:11434")
OUT = os.path.join(HERE, os.environ.get("BENCH_OUT", "results.jsonl"))
# the server, not the model: such a run says nothing and is marked "infra"
INFRA = re.compile(r"(?i)connection error|connectionerror|connection refused|actively refused|"
                   r"max retries exceeded|read timed out|cannot connect|server error|internal server error")


def kill_tree(pid):
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
    else:
        import signal
        os.killpg(os.getpgid(pid), signal.SIGKILL)


def run_tree(cmd, cwd, log, env=None, timeout=900, shell=False):
    """Run and wait; a timeout or an interrupt kills the whole tree (subprocess.run's
    timeout kills only the direct child: a `cmd /c pi` or `sh` left its child running)."""
    p = subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env, shell=shell)
    try:
        p.wait(timeout=timeout)
        return "done"
    except subprocess.TimeoutExpired:
        kill_tree(p.pid)
        p.wait()
        return "timeout"
    except BaseException:
        kill_tree(p.pid)
        raise


def status_of(status, logpath):
    with open(logpath, encoding="utf-8", errors="replace") as f:
        return "infra" if INFRA.search(f.read()) else status

SCRIPT = """\
/proc gate on action-required-dev
/read calc.py
/run python calc.py
/agent {agent} fix the indentation error in calc.py
/run python calc.py
/read calc.py
/agent {agent} fix the ZeroDivisionError in calc.py: divide(a, b) must return None when b is 0
/run python calc.py
/read calc.py
/agent {agent} add the other arithmetic functions to calc.py: add(a, b), sub(a, b), mult(a, b)
/read calc.py
/agent {agent} create expr.py: import add, sub, mult from calc and print sub(mult(b, b), mult(4, mult(a, c))) for a = 1, b = 5, c = 6
/run python expr.py
"""

# --bare: the same four agent steps without the script's /run and /read between them
# (a control for the duel: what the checks between the steps give, apart from the agent)
SCRIPT_BARE = "".join(l + "\n" for l in SCRIPT.splitlines()
                      if not l.startswith(("/run ", "/read ")))

# --one: one task for the whole job, no function names given (scored without expr.py)
ONE_TASK = "fix all errors in calc.py and add the remaining arithmetic functions"
SCRIPT_ONE = """\
/proc gate on action-required-dev
/read calc.py
/run python calc.py
/agent {agent} """ + ONE_TASK + """
/run python calc.py
"""

CHECK = r'''
import json, subprocess, sys
r = {}
try:
    import calc
    r["import"] = "ok"
except BaseException as e:
    r["import"] = type(e).__name__ + ": " + str(e)[:60]
    print(json.dumps(r)); sys.exit()
NAMES = {"add": ["add", "sum", "plus", "addition"], "sub": ["sub", "subtract", "minus", "subtraction"],
         "mult": ["mult", "multiply", "mul", "times", "product", "multiplication"], "divide": ["divide", "div"]}
def t(f, *a):
    name = next((n for n in NAMES[f] if callable(getattr(calc, n, None))), None)
    if name is None:
        return "ERR missing"
    try:
        return getattr(calc, name)(*a)
    except BaseException as e:
        return "ERR " + type(e).__name__
r["divide"] = [t("divide", 10, 2), t("divide", 5, 0)]
r["add"], r["sub"], r["mult"] = t("add", 2, 3), t("sub", 7, 2), t("mult", 4, 6)
import os
try:
    if not os.path.exists("expr.py"):
        raise FileNotFoundError
    p = subprocess.run([sys.executable, "expr.py"], capture_output=True, text=True, timeout=20)
    r["expr"] = (p.stdout.strip() or p.stderr.strip().splitlines()[-1])[:60] if (p.stdout or p.stderr) else ""
except FileNotFoundError:
    r["expr"] = "missing"
except Exception as e:
    r["expr"] = "ERR " + type(e).__name__
print(json.dumps(r))
'''

WANT = {"import": "ok", "divide": [5.0, None], "add": 5, "sub": 5, "mult": 24, "expr": "1"}


def score(r, one=False):
    ok = {k: r.get(k) == v for k, v in WANT.items()}
    if isinstance(r.get("expr"), str):
        ok["expr"] = r["expr"].strip().split()[-1:] in (["1"], ["1.0"])
    if one:
        ok.pop("expr")
    return ok


def run_one(model, agent, n, params=(), one=False, bare=False):
    kind = "__one" if one else "__bare" if bare else ""
    tag = f"{model.replace(':', '_').replace('/', '_')}__{agent}{kind}__{n}"
    d = os.path.join(HERE, "runs", tag)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(os.path.join(d, ".1bcoder", "agents"))
    shutil.copyfile(ORIGINAL, os.path.join(d, "calc.py"))
    for a in ("codex", "codexold"):
        shutil.copyfile(os.path.join(HERE, "agents", a + ".txt"), os.path.join(d, ".1bcoder", "agents", a + ".txt"))
    os.makedirs(os.path.join(d, ".1bcoder", "proc"))
    shutil.copyfile(r"C:\Projects\1bcoder\_bcoder_data\proc\action-required.py",
                    os.path.join(d, ".1bcoder", "proc", "action-required-dev.py"))
    script = os.path.join(d, "bench.txt")
    with open(script, "w", encoding="utf-8") as f:
        # one context for every model (else the model's maximum: ministral-3:3b 262144 -> HTTP 500)
        f.write("/ctx 8192\n/param num_ctx 8192\n" +"".join(f"/param {k} {v}\n" for k, v in params) + (SCRIPT_ONE if one else SCRIPT_BARE if bare else SCRIPT).format(agent=agent))
    env = dict(os.environ, PYTHONIOENCODING="utf-8", NO_COLOR="1", PYTHONUNBUFFERED="1")
    t0 = time.time()
    with open(os.path.join(d, "log.txt"), "w", encoding="utf-8") as log:
        log.write(f"[bench] host {HOST} model {model}\n")
        log.flush()
        status = run_tree([sys.executable, CHAT, "--scriptapply", script.replace("\\", "/"),
                           "--host", HOST, "--model", model], d, log, env=env, timeout=900)
    secs = int(time.time() - t0)
    status = status_of(status, os.path.join(d, "log.txt"))
    p = subprocess.run([sys.executable, "-c", CHECK], cwd=d, capture_output=True, text=True, timeout=60)
    try:
        r = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        r = {"import": "check failed: " + (p.stderr.strip()[-80:] or p.stdout.strip()[-80:])}
    logtext = open(os.path.join(d, "log.txt"), encoding="utf-8", errors="replace").read()
    edits = {k: logtext.count(k) for k in ("[replace_def]", "error: [replace_def]", "[add_def]",
                                           "error: [add_def]", "[patched", "SEARCH text not found",
                                           "could not parse SEARCH")}
    ok = score(r, one)
    line = {"model": model, "agent": agent + ("/one" if one else "/bare" if bare else ""), "run": n, "secs": secs, "status": status,
            "passed": sum(ok.values()), "of": len(ok), "ok": ok, "result": r,
            "edits": {k: v for k, v in edits.items() if v}, "dir": d}
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    print(f"{model:32} {line['agent']:9} #{n} {line['passed']}/{line['of']} {secs:4}s {status}  {r}  {line['edits']}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--agents", default="codex,codexold")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--param", action="append", default=[], help="key=value, e.g. temperature=0.4")
    ap.add_argument("--one", action="store_true", help="one task for the whole job (ONE_TASK)")
    ap.add_argument("--bare", action="store_true", help="no /run or /read between the steps")
    a = ap.parse_args()
    for n in range(1, a.runs + 1):
        for model in a.models:
            for agent in a.agents.split(","):
                run_one(model, agent, n, [p.split("=", 1) for p in a.param], one=a.one, bare=a.bare)


if __name__ == "__main__":
    main()
