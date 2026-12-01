"""exp17.17 — no agent: the search done by a script, a small model only reads and explains.

The author's idea (2026-11-05): the 1-2B models cannot drive a search (exp17.13, exp17.16), so let a script do
it — boyan's words into magura with the task, magura's top 5 read (/smartread, no model), then ONE question
to the model: in which file is the logic this task is about, and how does it work?

A 1bcoder script per run (`chat.py --scriptapply`, this session's 1bcoder):
  fixed   /run magura triangulate "<task>" --top-n 5 (boyan's D-masks words go in by magura itself) ->
          /smartread $ 400 -- <task> -> the question
  walk    /flow boyan <task> (the same model picks boyan's words) -> /run magura triangulate
          "<task> {{boyan_words}}" (the words the walk chose + the first words of the files it reached) ->
          /smartread -> the question
Models: lfm2.5:8b, lfm3:1.7b, gemma3:1b (the GPU host, `-16k` copies), qwen3:1.7b and LiquidAI lfm2.5-1.2b
(this machine; not on the GPU host). VibeThinker is on neither. The 6 tasks of exp17.16, on its worktree.
Measured: gold in magura's top 5 (what the model could see), the file the answer names first (gold?), any
gold named; the explanation by hand (README). Seconds.

Run:  python run.py --model gemma3:1b-16k --gpu [fixed walk] [--tasks ...]
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.environ.get("TEMP", "/tmp")
WS = os.path.join(TMP, "exp17_16", "sqlfluff")              # exp17.16's worktree with the past's indexes
CHAT = r"C:\Projects\1bcoder\chat.py"
FLOW = r"C:\Projects\1bcoder\_bcoder_data\flows\boyan.py"
E165 = os.path.join(HERE, "..", "exp16.5", "tasks_paraphrased.jsonl")
TASKS = ["8659", "8513", "8658", "8647", "8617", "8674"]
ARMS = ["fixed", "walk"]
GPU, LOCAL = "http://192.168.0.229:11434", "http://localhost:11434"
THINK = []                                                   # ["/param think false"] for a model that can think
READ = 400                                                   # tokens per file for /smartread
QUESTION = ("Task: {task}\n\nThe files above were found for this task. In which file is the logic this task is "
            "about? Name that file first (its path as shown), then explain in 3-5 sentences how that logic works "
            "and what would have to change for the task.")
PATH_RE = re.compile(r"[\w./\\-]+\.(?:py|sql|yml|yaml|cfg|rs|md|toml|txt|json|ini|rst)\b")


def script(task, arm, tid=None):
    """fixed: the context (magura's top 5 read) is the same for every model — built once per task by
    `--prepare` (no model call) and loaded here, so every model answers on the very same context."""
    words = " {{boyan_words}}" if arm == "walk" else ""
    lines = ["/ctx 16384"] + THINK + ["/param run_timeout 300", "/param timeout 900", "/var set boyan_words="]
    nl = chr(10)
    if arm == "fixed" and tid:
        return nl.join(lines + [f"/ctx load .1bcoder/ctx/exp17_17_{tid}.txt", "<<<",
                                QUESTION.format(task=task), ">>>", "/save .1bcoder/exp17_17-answer.md"]) + nl
    if arm == "prepare":
        return nl.join(lines + [f'/run magura triangulate "{task}" --format paths --top-n 5 --singles 0',
                                f"/smartread $ {READ} -- {task}", f"/ctx save exp17_17_{tid}"]) + nl
    if arm == "walk":
        lines.append(f"/flow boyan {task}")
    lines += [f'/run magura triangulate "{task}{words}" --format paths --top-n 5 --singles 0',
              f"/smartread $ {READ} -- {task}",
              "<<<", QUESTION.format(task=task), ">>>",
              "/save .1bcoder/exp17_17-answer.md"]
    return "\n".join(lines) + "\n"


def prep(task, tid, host, model):
    """The shared context of the fixed arm: magura's top 5 for the task, read by /smartread; no model call."""
    d = os.path.join(HERE, "runs", "_contexts", tid)
    os.makedirs(d, exist_ok=True)
    sp = os.path.join(d, "prepare.txt")
    open(sp, "w", encoding="utf-8").write(script(task, "prepare", tid))
    env = dict(os.environ, PYTHONIOENCODING="utf-8", NO_COLOR="1", PYTHONWARNINGS="ignore")
    with open(os.path.join(d, "log.txt"), "w", encoding="utf-8") as log:
        subprocess.run([sys.executable, CHAT, "--scriptapply", sp.replace("\\", "/"), "--host", host, "--model", model],
                       cwd=WS, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=900)


def status():
    return set(subprocess.run(["git", "-C", WS, "status", "--porcelain", "--untracked-files=all"], capture_output=True,
                              text=True, encoding="utf-8", errors="replace").stdout.splitlines())


def main():
    args = sys.argv[1:]
    model, host, tasks, wall = None, LOCAL, TASKS, 900
    if "--model" in args:
        i = args.index("--model"); model = args[i + 1]; del args[i:i + 2]
    if "--gpu" in args:
        args.remove("--gpu"); host = GPU
    if "--tasks" in args:
        i = args.index("--tasks"); tasks = args[i + 1].split(","); del args[i:i + 2]
    arms = args or ARMS
    global THINK
    import urllib.request
    try:                                                     # think off, only where the model has it (a gemma would refuse)
        caps = json.load(urllib.request.urlopen(urllib.request.Request(f"{host}/api/show", json.dumps(
            {"model": model}).encode(), {"Content-Type": "application/json"}), timeout=30)).get("capabilities") or []
    except Exception:
        caps = []
    THINK = ["/param think false"] if "thinking" in caps else []
    print(f"{model}: capabilities {caps} -> {THINK or 'no think param'}", flush=True)
    os.makedirs(os.path.join(WS, ".1bcoder", "flows"), exist_ok=True)
    with open(FLOW, encoding="utf-8") as f, open(os.path.join(WS, ".1bcoder", "flows", "boyan.py"), "w", encoding="utf-8") as g:
        g.write(f.read())
    prior = {r["task"]: r for r in map(json.loads, open(E165, encoding="utf-8"))}
    tag = model.replace(":", "-").replace("/", "-")
    for arm in arms:
        for t in tasks:
            r, gold = prior[t], prior[t]["gold"]
            d = os.path.join(HERE, "runs", tag, f"{arm}__{t}")
            os.makedirs(d, exist_ok=True)
            sp = os.path.join(d, "script.txt")
            if arm == "fixed" and not os.path.isfile(os.path.join(WS, ".1bcoder", "ctx", f"exp17_17_{t}.txt")):
                prep(r["query"], t, host, model)
            open(sp, "w", encoding="utf-8").write(script(r["query"], arm, t))
            ans = os.path.join(WS, ".1bcoder", "exp17_17-answer.md")
            if os.path.exists(ans):
                os.remove(ans)
            before = status()
            env = dict(os.environ, PYTHONIOENCODING="utf-8", NO_COLOR="1", PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore")
            t0, st = time.time(), "done"
            with open(os.path.join(d, "log.txt"), "w", encoding="utf-8") as log:
                p = subprocess.Popen([sys.executable, CHAT, "--scriptapply", sp.replace("\\", "/"), "--host", host,
                                      "--model", model], cwd=WS, stdout=log, stderr=subprocess.STDOUT, env=env)
                try:
                    p.wait(timeout=wall)
                except subprocess.TimeoutExpired:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
                    p.wait()
                    st = "timeout"
            secs = int(time.time() - t0)
            log = open(os.path.join(d, "log.txt"), encoding="utf-8", errors="replace").read()
            plain = re.sub(r"\x1b\[[0-9;]*m", "", log)
            if arm == "fixed":                                # the shared context's own log holds magura's list
                plain = re.sub(r"\x1b\[[0-9;]*m", "", open(os.path.join(HERE, "runs", "_contexts", t, "log.txt"),
                                                          encoding="utf-8", errors="replace").read())
            top5 = [l.strip() for l in plain.splitlines() if re.fullmatch(r"[\w./-]+\.\w+", l.strip())][:5]
            answer = open(ans, encoding="utf-8", errors="replace").read() if os.path.exists(ans) else ""
            named = list(dict.fromkeys(x.replace("\\", "/").strip("./`'\"") for x in PATH_RE.findall(answer)))
            hit = lambda p: any(g == p or g.endswith("/" + p) or p.endswith("/" + g) for g in gold)
            row = {"model": model, "host": host, "arm": arm, "task": t, "gold": gold, "status": st, "seconds": secs,
                   "top5": top5, "gold_in_top5": [f for f in top5 if hit(f)], "first_named": named[0] if named else None,
                   "first_is_gold": bool(named) and hit(named[0]), "gold_named": [x for x in named if hit(x)],
                   "changed_by_agent": sorted(status() - before), "answer": answer[-4000:]}
            open(os.path.join(d, "check.json"), "w", encoding="utf-8").write(json.dumps(row, indent=1, ensure_ascii=False))
            with open(os.path.join(HERE, f"runs_{tag}.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{model:28s} {arm:6s} {t} {st:7s} {secs:4d}s  gold in top5 {len(row['gold_in_top5'])}/{len(gold)}  "
                  f"first named {'GOLD' if row['first_is_gold'] else '-   '} {row['first_named']}", flush=True)


if __name__ == "__main__":
    main()
