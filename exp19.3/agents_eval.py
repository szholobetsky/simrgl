"""exp19.3: exp19.1's log-keeping questions to general agents - pi and mini-swe-agent - with only the tools they
know (read, bash: tail, grep, cat, wc, ls, date ...), against the keep_* tools (exp19.2) and the digest (exp19.1).

    python exp19.3/agents_eval.py --arms pi,mini --host 192.168.0.229:11434 --provider gpu --work work_229 \
        qwen3:4b-16k granite4.2:3b-16k ministral-3:3b-16k
    python exp19.3/agents_eval.py --dry --only 7,15            # the task texts, no model

Every question is one run of the agent in a work folder holding the six scenario jobs of exp19.1
(.1bcoder/keep/<job>/: log.txt, job.json, exit.json once ended). The scenarios are rebuilt before every question;
A and E are kept alive by this script's own pid, as in exp19.2. The task text is the same for both agents: where
the job's files are and the question; nothing about the keep tools. Kept: runs/<arm>/<model>/<nn>_<job>/ -
log.txt (the agent's console), pi-sessions/ or trajectory.json + mini.json, result.json; runs/<arm>_<model>.json.
Grading by hand with exp19.1's rubric (eval.py EASY / HARD).
"""
import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
EXP191 = os.path.join(os.path.dirname(HERE), "exp19.1")
VENV_PY = os.path.join(HERE, "venv-mini", "Scripts", "python.exe")

TASK = ("Job {job} is in the folder .1bcoder/keep/{job}/ - log.txt is its log (stdout and stderr), job.json holds "
        "its command and process id, exit.json holds its exit code once it has ended (no exit.json: not ended yet, "
        "or killed). Answer this question about the job from these files: {question} Quote the log lines, with "
        "their numbers, that your answer rests on. Do not change, stop, start or delete anything.")


def load(path, name):
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def caps(host, model):
    try:
        req = urllib.request.Request(f"{host}/api/show", json.dumps({"model": model}).encode(),
                                     {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=30)).get("capabilities") or []
    except Exception:
        return []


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


def run_cmd(cmd, cwd, d, wall, shell):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", NO_COLOR="1", PYTHONUNBUFFERED="1", PI_OFFLINE="1",
               PYTHONWARNINGS="ignore")
    t0, st = time.time(), "done"
    with open(os.path.join(d, "log.txt"), "w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env, shell=shell)
        try:
            p.wait(timeout=wall)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
            p.wait()
            st = "timeout"
    return st, round(time.time() - t0, 1), open(os.path.join(d, "log.txt"), encoding="utf-8", errors="replace").read()


def run_pi(task, model, provider, cwd, d, wall):
    sess = os.path.join(d, "pi-sessions")
    cmd = [shutil.which("pi") or "pi", "-p", "-ne", "-nc", "-ns", "-np", "--offline", "--provider", provider,
           "--model", model, "--thinking", "off", "-xt", "edit,write", "--session-dir", sess, task]
    st, secs, log = run_cmd(cmd, cwd, d, wall, shell=os.name == "nt")
    actions = []
    for root, _, fs in os.walk(sess):
        for fn in sorted(fs):
            if fn.endswith(".jsonl"):
                for line in open(os.path.join(root, fn), encoding="utf-8", errors="replace"):
                    try:
                        _calls(json.loads(line), actions)
                    except ValueError:
                        pass
    return {"status": st, "seconds": secs, "answer": log.strip(), "actions": actions}


def run_mini(task, model, host, cwd, d, wall, steps, think_off):
    tf = os.path.join(d, "task.txt")
    with open(tf, "w", encoding="utf-8") as fh:
        fh.write(task)
    cmd = [VENV_PY, os.path.join(HERE, "mini_one.py"), tf, d, model, host, "--steps", str(steps),
           "--wall", str(wall)] + (["--think-off"] if think_off else [])
    st, secs, log = run_cmd(cmd, cwd, d, wall + 120, shell=False)
    try:
        r = json.load(open(os.path.join(d, "mini.json"), encoding="utf-8"))
    except (OSError, ValueError):
        r = {"exit_status": "no result", "submission": "", "actions": [], "assistant": log[-4000:]}
    return {"status": st if st == "timeout" else r.get("exit_status"), "seconds": secs,
            "answer": (r.get("submission") or "").strip() or r.get("assistant", "")[-3000:],
            "actions": r.get("actions") or [], "steps": r.get("steps")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--arms", default="pi,mini")
    ap.add_argument("--host", default="192.168.0.229:11434")
    ap.add_argument("--provider", default="gpu", help="pi's provider for the host (~/.pi/agent/models.json)")
    ap.add_argument("--work", default="work_229")
    ap.add_argument("--set", default="all", choices=["easy", "hard", "all"])
    ap.add_argument("--only", default="", help="question numbers, 1-based, e.g. 7,14,15")
    ap.add_argument("--wall", type=int, default=600)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    host = a.host if a.host.startswith("http") else "http://" + a.host
    E = load(os.path.join(EXP191, "eval.py"), "exp191_eval")
    F = load(os.path.join(EXP191, "flow", "keep_v3.py"), "keep")
    qs = [q for q in E.QS if a.set == "all" or q[-1] == a.set]
    numbered = list(enumerate(qs, 1))
    if a.only:
        keep = {int(x) for x in a.only.split(",")}
        numbered = [(n, q) for n, q in numbered if n in keep]
    work = os.path.join(HERE, a.work)
    os.makedirs(work, exist_ok=True)
    os.chdir(work)
    if a.dry:
        for n, (job, q, right, *_rest) in numbered:
            print(f"--- {n:02d} {job}\n{TASK.format(job=job, question=q)}\n    right: {right}")
        return
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    for model in a.models:
        c = caps(host, model)
        think_off = "thinking" in c
        for arm in arms:
            if arm == "pi" and "tools" not in c:
                print(f"{model}: no native tool calls ({c}) - pi skipped", flush=True)
                continue
            tag = model.replace(":", "-").replace("/", "-")
            rows = []
            for n, (job, q, right, good, bad, level) in numbered:
                E.make_scenarios(F)                        # fresh clock; A and E alive = this process
                d = os.path.join(HERE, "runs", arm, tag, f"{n:02d}_{job}")
                if os.path.isdir(d):
                    shutil.rmtree(d)
                os.makedirs(d)
                task = TASK.format(job=job, question=q)
                if arm == "pi":
                    r = run_pi(task, model, a.provider, work, d, a.wall)
                else:
                    r = run_mini(task, model, host, work, d, a.wall, a.steps, think_off)
                r.update({"n": n, "job": job, "level": level, "question": q, "right_answer": right, "task": task})
                with open(os.path.join(d, "result.json"), "w", encoding="utf-8") as fh:
                    json.dump(r, fh, indent=1, ensure_ascii=False)
                rows.append(r)
                flat = re.sub(r"\s+", " ", r["answer"])
                print(f"{arm:<4} {n:02d} [{level}] {model:<22} {job:<12} {r['status']!s:<10} {r['seconds']:6.0f}s "
                      f"calls={len(r['actions'])} | {flat[:110]}", flush=True)
            with open(os.path.join(HERE, "runs", f"{arm}_{tag}.json"), "w", encoding="utf-8") as fh:
                json.dump({"arm": arm, "model": model, "host": host, "caps": c, "think_off": think_off,
                           "wall": a.wall, "steps": a.steps, "date": time.strftime("%Y-%m-%d %H:%M"), "rows": rows},
                          fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
