"""exp17.16 — one small model, good tools, two agents: does granite4.1:3b get to the point of a task, and where
does it get closer — 1bcoder with the task_research script or pi-dev?

The same model (granite4.1:3b, Ollama on localhost, context 16k for both), the same tools, the same 6 tasks
(exp16.5's newcomer paraphrases: exp17.14's five + 8674 DuckDB CHECKPOINT, a task that creates files — GAP),
on a worktree of exp16.5's cut (the commit before the tasks) with every index of the past: simargl,
svitovyd, gamayun, boyan (`past`, with gaps.json).
  1b        1bcoder (C:\\Projects\\1bcoder\\chat.py --scriptapply) running _bcoder_data/scripts/task_research.txt:
            /flow boyan <task> (the walk, its result in the context), then /ask told to call /search_code
            (= magura) itself with the task's words + the boyan words it judges fit, read, propose, check
  pi        pi -p (native tool calls; read, bash, grep, find, ls — no edit / write), the three commands
            described in the system prompt (pi_tools.md); the model decides the order
  pi+order  the same + one paragraph of the order that worked in exp17.14 (pi_order.md)
The question is the same in every arm (the /ask line of task_research). Nothing is edited: after a run every
file the agent changed or created is restored / removed (and listed in check.json).
Measured per run: gold files named in the answer (top 10 named) / read; boyan and magura called and with what
words; turns, seconds. "To the point" 0-3 is scored by hand afterwards (README: the rubric written before).

Run:  python run.py [arm ...] [--model M] [--gpu] [--tasks 8659,8674] [--wall 1800] [--no-sampling]
      (one model at a time on the host; SAMPLING baked into an Ollama copy <model>-s unless --no-sampling)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.environ.get("TEMP", "/tmp")
CUT = os.path.join(TMP, "exp16_plan", "cut")
MAIN = os.path.join(TMP, "exp16_plan", "sqlfluff")            # the repository the cut is a worktree of
WS = os.path.join(TMP, "exp17_16", "sqlfluff")
CHAT = r"C:\Projects\1bcoder\chat.py"
BDATA = r"C:\Projects\1bcoder\_bcoder_data"
E165 = os.path.join(HERE, "..", "exp16.5", "tasks_paraphrased.jsonl")
MODEL = "granite4.1:3b"
HOST = "http://localhost:11434"
PI_PROVIDER = "ollama"                                         # ~/.pi/agent/models.json: localhost:11434
CTX = 16384                                                    # what Ollama gives pi here (OLLAMA_CONTEXT_LENGTH)
TASKS = ["8659", "8513", "8658", "8647", "8617", "8674"]
ARMS = ["1b", "pi", "pi+order"]
VENV_MINI = os.path.join(TMP, "exp17_16", "venv-mini", "Scripts", "python.exe")   # mini-swe-agent's own venv
GPU = "http://192.168.0.229:11434"                            # --gpu: this host, pi's provider "gpu"
THINKS, TOOLS = False, True                                   # the model's capabilities (Ollama /api/show), set in main
# Sampling for every harness (the author, 2026-11-06: qwen3:4b stalled in 1bcoder's walk without them). Baked into
# an Ollama copy `<model>-s` at the start, so all three harnesses get the same: pi talks to Ollama's
# OpenAI-compatible endpoint, which has no repeat_penalty; `--no-sampling` runs the model as it is.
SAMPLING = {"num_predict": 700, "temperature": 0.2, "repeat_penalty": 1.2}


def sampled(model):
    """An Ollama copy of the model with SAMPLING (and its num_ctx) as defaults; registered for pi too."""
    import urllib.request
    name = model.split(":")[0] + ":" + (model.split(":")[1] if ":" in model else "latest") + "-s"
    body = {"model": name, "from": model, "parameters": dict(SAMPLING, num_ctx=CTX), "stream": False}
    urllib.request.urlopen(urllib.request.Request(f"{HOST}/api/create", json.dumps(body).encode(),
                                                  {"Content-Type": "application/json"}), timeout=600).read()
    path = os.path.expanduser(os.path.join("~", ".pi", "agent", "models.json"))   # holds a key: never printed
    try:
        cfg = json.load(open(path, encoding="utf-8"))
        models = cfg["providers"][PI_PROVIDER].setdefault("models", [])
        if not any(m.get("id") == name for m in models):
            models.append({"id": name})
            json.dump(cfg, open(path, "w", encoding="utf-8"), indent=2)
    except (OSError, KeyError, ValueError) as ex:
        print(f"pi: {name} not registered ({type(ex).__name__}); the pi arms may fail", flush=True)
    return name
QUESTION = ("find the files related to this task: {task}. boyan's result above gives the project's own words "
            "for it (the path of chosen words, the files, their words) and maybe a GAP line (a file the task may "
            "create). First call /search_code with the task's words AND the boyan words you think fit the task. "
            "Read the most relevant files. Then propose the candidate files to change (and the new file of a GAP "
            "line if the task needs one), and check the logic: say for each why it is part of this change.")
PI_QUESTION = ("Find the files related to this task: {task}. Use the repository's own search tools (boyan, "
               "magura). Read the most relevant files. Then propose the candidate files to change (and a new "
               "file if the task needs one), and check the logic: say for each why it is part of this change. "
               "Do not edit any file.")
PATH_RE = re.compile(r"[\w./\\-]+\.(?:py|sql|yml|yaml|cfg|rs|md|toml|txt|json|ini|rst)\b")


def sh(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)


def workspace():
    """A worktree of the cut's commit with the past's indexes (built once)."""
    if os.path.isdir(os.path.join(WS, ".boyan", "past")):
        return
    head = sh(["git", "-C", os.path.join(CUT, "sqlfluff"), "rev-parse", "HEAD"]).stdout.strip()
    os.makedirs(os.path.dirname(WS), exist_ok=True)
    r = sh(["git", "-C", MAIN, "worktree", "add", "--detach", WS, head])
    if r.returncode:
        sys.exit(r.stderr)
    for d in (".simargl", ".svitovyd"):
        shutil.copytree(os.path.join(CUT, "sqlfluff", d), os.path.join(WS, d))
    shutil.copytree(os.path.join(CUT, "sqlfluff", ".boyan", "past"), os.path.join(WS, ".boyan", "past"))
    shutil.copytree(os.path.join(CUT, "gamayun_home", "past"), os.path.join(WS, ".gamayun", "past"))
    os.makedirs(os.path.join(WS, ".1bcoder", "flows"), exist_ok=True)


def status():
    return set(sh(["git", "-C", WS, "status", "--porcelain", "--untracked-files=all"]).stdout.splitlines())


def restore(before):
    """Undo what an agent changed: tracked files checked out, new files removed. -> the list."""
    done = []
    for line in sorted(status() - before):
        st, path = line[:2], line[3:].strip().strip('"')
        if path.startswith((".1bcoder/", ".simargl/", ".svitovyd/", ".boyan/", ".gamayun/")):
            continue
        if st == "??":
            p = os.path.join(WS, path)
            if os.path.isfile(p):
                os.remove(p)
        else:
            sh(["git", "-C", WS, "checkout", "--", path])
        done.append(line)
    return done


def run_1b(task, d, wall):
    shutil.copyfile(os.path.join(BDATA, "flows", "boyan.py"), os.path.join(WS, ".1bcoder", "flows", "boyan.py"))
    ans = os.path.join(WS, ".1bcoder", "task_research-answer.md")
    if os.path.exists(ans):
        os.remove(ans)
    script = os.path.join(d, "task_research.txt")
    with open(script, "w", encoding="utf-8") as f:              # task_research.txt with the task in it
        f.write(f"/ctx {CTX}\n" + ("/param think false\n" if THINKS else "") + "/param run_timeout 300\n/param timeout 900\n"
                f"/flow boyan {task}\n/ask {QUESTION.format(task=task)}\n/save .1bcoder/task_research-answer.md\n")
    cmd = [sys.executable, CHAT, "--scriptapply", script.replace("\\", "/"), "--host", HOST, "--model", MODEL]
    status_, secs, log = _run(cmd, d, wall, shell=False)
    answer = open(ans, encoding="utf-8", errors="replace").read() if os.path.exists(ans) else ""
    plain = re.sub(r"\x1b\[[0-9;]*m", "", log)
    actions = ["/flow boyan"] + re.findall(r"^\[\w+\] action:\s*(.*)$", plain, re.M)
    return status_, secs, answer, actions, log


def run_mini(tid, d, wall):
    """mini-swe-agent through mini_run.py (its own venv), the same model and host."""
    cmd = [VENV_MINI, os.path.join(HERE, "mini_run.py"), tid, d, "--steps", "30", "--wall", str(wall)]
    st, secs, log = _run(cmd, d, wall + 120, shell=False, extra={"MINI_MODEL": MODEL, "MINI_HOST": HOST,
                                                                  "MINI_THINK_OFF": "1" if THINKS else "0",
                                                                  "MSWEA_COST_TRACKING": "ignore_errors"})
    try:
        r = json.load(open(os.path.join(d, "mini.json"), encoding="utf-8"))
    except (OSError, ValueError):
        r = {"exit_status": "no result", "submission": "", "actions": [], "assistant": ""}
    if r.get("exit_status") not in ("Submitted", None):
        st = r.get("exit_status") or st
    return st, secs, (r.get("submission") or "") + chr(10) + (r.get("assistant") or ""), r.get("actions") or [], log


def run_pi(task, d, wall, order):
    sysp = open(os.path.join(HERE, "pi_tools.md"), encoding="utf-8").read()
    if order:
        sysp += "\n" + open(os.path.join(HERE, "pi_order.md"), encoding="utf-8").read()
    sp = os.path.join(d, "system_append.md")
    open(sp, "w", encoding="utf-8").write(sysp)
    sess = os.path.join(d, "pi-sessions")
    cmd = [shutil.which("pi") or "pi", "-p", "-ne", "-nc", "-ns", "-np", "--offline", "--provider", PI_PROVIDER,
           "--model", MODEL, "--thinking", "off", "-xt", "edit,write", "--append-system-prompt", sp, "--session-dir", sess,
           PI_QUESTION.format(task=task)]
    status_, secs, log = _run(cmd, d, wall, shell=os.name == "nt")
    actions = []
    for root, _, fs in os.walk(sess):
        for fn in sorted(fs):
            if fn.endswith(".jsonl"):
                for line in open(os.path.join(root, fn), encoding="utf-8", errors="replace"):
                    try:
                        _calls(json.loads(line), actions)
                    except ValueError:
                        pass
    return status_, secs, log, actions, log


def _calls(x, out):
    """pi's session lines: every toolCall block, as "name: command or path"."""
    if isinstance(x, dict):
        if x.get("type") == "toolCall":
            a = x.get("arguments") or {}
            out.append(f"{x.get('name')}: " + str(a.get("command") or a.get("path") or json.dumps(a))[:300])
            return
        for v in x.values():
            _calls(v, out)
    elif isinstance(x, list):
        for v in x:
            _calls(v, out)


def _run(cmd, d, wall, shell, extra=None):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", NO_COLOR="1", PYTHONUNBUFFERED="1", PI_OFFLINE="1",
               PYTHONWARNINGS="ignore", **(extra or {}))      # no library warning in a model's tool output
    t0, st = time.time(), "done"
    with open(os.path.join(d, "log.txt"), "w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, cwd=WS, stdout=log, stderr=subprocess.STDOUT, env=env, shell=shell)
        try:
            p.wait(timeout=wall)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
            p.wait()
            st = "timeout"
    return st, int(time.time() - t0), open(os.path.join(d, "log.txt"), encoding="utf-8", errors="replace").read()


def score(answer, actions, gold):
    norm = lambda p: p.replace("\\", "/").strip("./`'\"")
    named = list(dict.fromkeys(norm(p) for p in PATH_RE.findall(answer)))
    hit = lambda p: any(g == p or g.endswith("/" + p) or p.endswith("/" + g) for g in gold)
    acts = " ".join(actions)
    read = [g for g in gold if g in acts.replace("\\", "/")]
    return {"named": named[:20], "gold_named": sorted({g for g in gold for p in named[:10] if hit(p) and
                                                       (g == p or g.endswith("/" + p) or p.endswith("/" + g))}),
            "gold_read": read, "boyan_calls": len(re.findall(r"\bboyan\b|/flow boyan", acts)),
            "magura_calls": len(re.findall(r"magura|/search_code", acts)), "actions": len(actions)}


def main():
    args = sys.argv[1:]
    wall = 1800
    tasks = TASKS
    if "--wall" in args:
        i = args.index("--wall"); wall = int(args[i + 1]); del args[i:i + 2]
    if "--tasks" in args:
        i = args.index("--tasks"); tasks = args[i + 1].split(","); del args[i:i + 2]
    global MODEL, HOST, PI_PROVIDER
    if "--model" in args:
        i = args.index("--model"); MODEL = args[i + 1]; del args[i:i + 2]
    if "--gpu" in args:
        args.remove("--gpu"); HOST, PI_PROVIDER = GPU, "gpu"
    sampling = "--no-sampling" not in args
    if not sampling:
        args.remove("--no-sampling")
    arms = args or ARMS
    if sampling:
        MODEL = sampled(MODEL)
        print(f"sampling {SAMPLING} -> {MODEL}", flush=True)
    global THINKS, TOOLS
    import urllib.request
    try:                                       # think off where the model has it; pi only with native tools
        caps = json.load(urllib.request.urlopen(urllib.request.Request(f"{HOST}/api/show", json.dumps(
            {"model": MODEL}).encode(), {"Content-Type": "application/json"}), timeout=30)).get("capabilities") or []
    except Exception:
        caps = []
    THINKS, TOOLS = "thinking" in caps, "tools" in caps
    if not TOOLS:
        arms = [a for a in arms if not a.startswith("pi")]
    print(f"{MODEL}: {caps}; think off: {THINKS}; arms {arms}", flush=True)
    workspace()
    prior = {r["task"]: r for r in map(json.loads, open(E165, encoding="utf-8"))}
    tag = MODEL.replace(":", "-").replace("/", "-")
    out = os.path.join(HERE, f"runs_{tag}.jsonl")
    for arm in arms:
        for t in tasks:
            r = prior[t]
            d = os.path.join(HERE, "runs", tag, f"{arm.replace('+', '_')}__{t}")
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
            before = status()
            if arm == "1b":
                st, secs, answer, actions, log = run_1b(r["query"], d, wall)
            elif arm == "mini":
                st, secs, answer, actions, log = run_mini(t, d, wall)
            else:
                st, secs, answer, actions, log = run_pi(r["query"], d, wall, arm == "pi+order")
                answer = answer.split("\n", 0)[0]
            changed = restore(before)
            s = score(answer, actions, r["gold"])
            row = {"model": MODEL, "host": HOST, "arm": arm, "task": t, "query": r["query"], "gold": r["gold"], "status": st, "seconds": secs,
                   "changed_by_agent": changed, "answer": answer[-6000:], "action_list": actions} | s
            open(os.path.join(d, "check.json"), "w", encoding="utf-8").write(json.dumps(row, indent=1, ensure_ascii=False))
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{MODEL:24s} {arm:9s} {t}  {st:7s} {secs:5d}s  gold named {len(s['gold_named'])}/{len(r['gold'])}  "
                  f"read {len(s['gold_read'])}  boyan {s['boyan_calls']}  magura {s['magura_calls']}  "
                  f"actions {s['actions']}  changed {len(changed)}", flush=True)


if __name__ == "__main__":
    main()
