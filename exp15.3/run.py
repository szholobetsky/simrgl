"""exp15.3 — does /watch help 1bcoder edit a file step by step? exp15's calc bench, 1bcoder only.

exp15: on calc in four steps aider beat 1bcoder (18 vs 15-17 of 18, granite4.1:3b). The usual 1bcoder failure:
on the third step the model rewrote calc.py from an OLD copy in its history and lost `divide` or the new
functions; aider puts the current file, read from disk, into every request once. -> `/watch` (2026-10-30):
a watched file is read from disk for every request and never stored. Not measured until now.

Arms (the same four agent steps as exp15's SCRIPT, the same agent `codex`, gate, ctx 8192, num_predict 3000,
think off):
  read         exp15's script as it was: /read calc.py and /run between the steps (every read a copy in the
               history); the agent's own /read stores a copy in its context too — the baseline, on today's code
  watch        the person's /watch calc.py at the start instead of the script's /read lines (the /run checks
               stay); the agent unchanged — its own /read still stores a copy
  watch_agent  watch + `--watch` on every /agent: the agent's own /read becomes a watch, a file it writes
               (expr.py) is watched from then on; nothing of a file is stored anywhere — the candidate for
               every editing agent ("instead of read")
Scored by running the final folder (exp15's CHECK, 6 points: import, divide, add, sub, mult, expr).

Run:  python run.py [--models a,b] [--arms read,watch,watch_agent] [--runs 5] [--host URL] [--dry]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp15", "bench"))
from bench_def import CHAT, CHECK, ORIGINAL, SCRIPT, kill_tree, run_tree, score, status_of  # noqa: E402

GATE = r"C:\Projects\1bcoder\_bcoder_data\proc\action-required.py"
MODELS = ["granite4.1:3b", "ministral-3:3b", "qwen3.5:2b", "qwen2.5:3b"]   # exp15's, lfm3 left out (HTTP 500 there)
ARMS = ["watch", "watch_agent"]                                           # read = exp15 itself (the author: no read arm)
PARAMS = [("num_predict", 3000), ("think", "false"), ("timeout", 900)]   # as exp15's queue; HTTP timeout for a CPU host
OUT = os.path.join(HERE, "results.jsonl")


def script(arm, agent="codex"):
    lines = SCRIPT.format(agent=agent).splitlines()
    if arm == "read":
        return lines
    out = [lines[0], "/watch calc.py"]                                     # after the gate line
    for l in lines[1:]:
        if l.startswith("/read "):
            continue
        if arm == "watch_agent" and l.startswith("/agent "):
            l = l.replace(f"/agent {agent} ", f"/agent {agent} --watch ", 1)
        out.append(l)
    return out


def api(host, path, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(host + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def run_one(host, model, arm, n, wall=900):
    tag = f"{model.replace(':', '_').replace('/', '_')}__{arm}__{n}"
    d = os.path.join(HERE, "runs", tag)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(os.path.join(d, ".1bcoder", "agents"))
    os.makedirs(os.path.join(d, ".1bcoder", "proc"))
    shutil.copyfile(ORIGINAL, os.path.join(d, "calc.py"))
    shutil.copyfile(os.path.join(HERE, "agents", "codex.txt"), os.path.join(d, ".1bcoder", "agents", "codex.txt"))
    shutil.copyfile(GATE, os.path.join(d, ".1bcoder", "proc", "action-required-dev.py"))
    sp = os.path.join(d, "bench.txt")
    with open(sp, "w", encoding="utf-8") as f:
        f.write("/ctx 8192\n/param num_ctx 8192\n" + "".join(f"/param {k} {v}\n" for k, v in PARAMS)
                + "\n".join(script(arm)) + "\n")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", NO_COLOR="1", PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore")
    t0 = time.time()
    with open(os.path.join(d, "log.txt"), "w", encoding="utf-8") as log:
        log.write(f"[bench] host {host} model {model} arm {arm}\n")
        log.flush()
        st = run_tree([sys.executable, CHAT, "--scriptapply", sp.replace("\\", "/"), "--host", host, "--model", model],
                      d, log, env=env, timeout=wall)
    secs = int(time.time() - t0)
    st = status_of(st, os.path.join(d, "log.txt"))
    p = subprocess.run([sys.executable, "-c", CHECK], cwd=d, capture_output=True, text=True, timeout=60)
    try:
        r = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        r = {"import": "check failed: " + (p.stderr.strip()[-80:] or p.stdout.strip()[-80:])}
    text = open(os.path.join(d, "log.txt"), encoding="utf-8", errors="replace").read()
    marks = {k: text.count(k) for k in ("[replace_def]", "error: [replace_def]", "[add_def]", "error: [add_def]",
                                         "[save_code]", "— watched", "[watch]")}
    ok = score(r)
    row = {"model": model, "arm": arm, "run": n, "secs": secs, "status": st, "passed": sum(ok.values()),
           "of": len(ok), "ok": ok, "result": r, "marks": {k: v for k, v in marks.items() if v}, "dir": d}
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(f"{model:16} {arm:12} #{n} {row['passed']}/{row['of']} {secs:4}s {st:7} {r}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--host", default="http://192.168.0.229:11434")
    ap.add_argument("--wall", type=int, default=900, help="seconds per run (a CPU host: 2400)")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    models, arms = a.models.split(","), a.arms.split(",")
    if a.dry:
        for arm in arms:
            print(f"--- {arm}\n" + "\n".join(script(arm)))
        return
    have = {m["name"] for m in api(a.host, "/api/tags")["models"]}
    for model in models:                                   # one model at a time on the host; arms interleaved per run
        if model not in have:
            print(f"{model}: not on {a.host}, skipped", flush=True)
            continue
        while True:                                        # nothing else loaded on the host (one model at a time)
            other = [m["name"] for m in api(a.host, "/api/ps").get("models", []) if m["name"] != model]
            if not other:
                break
            print(f"host busy with {other}, waiting", flush=True)
            time.sleep(30)
        for n in range(1, a.runs + 1):
            for arm in arms:
                run_one(a.host, model, arm, n, a.wall)
        try:
            api(a.host, "/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
        except Exception as ex:
            print(f"unload {model}: {ex}", flush=True)


if __name__ == "__main__":
    main()
