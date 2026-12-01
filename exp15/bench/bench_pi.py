"""The calc bench through pi (pi-dev): the same four tasks, word for word, one
`pi -p` per task in one session (each sees the earlier ones, as the 1bcoder
agent sees the main context); pi runs python itself with its bash tool.

    python bench_pi.py <ollama model> [--runs N]

Checked with the same CHECK/score as bench_def.py; results go to results.jsonl
with agent "pi".
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import bench_def as bd

TASKS = [
    "fix the indentation error in calc.py",
    "fix the ZeroDivisionError in calc.py: divide(a, b) must return None when b is 0",
    "add the other arithmetic functions to calc.py: add(a, b), sub(a, b), mult(a, b)",
    "create expr.py: import add, sub, mult from calc and print sub(mult(b, b), mult(4, mult(a, c))) "
    "for a = 1, b = 5, c = 6",
]
PI = shutil.which("pi") or "pi"
# the pi provider of BENCH_HOST in ~/.pi/agent/models.json ("gpu" = 192.168.0.229)
PROVIDER = os.environ.get("BENCH_PI_PROVIDER", "gpu")


def state_files(d, i):
    """--scripted: what the 1bcoder script shows its agent before a step — calc.py and the
    output of `python calc.py` — as pi @files (a prompt with newlines cannot pass cmd /c).
    Kept outside the run folder so pi's own file tools never see them."""
    out = subprocess.run([sys.executable, "calc.py"], cwd=d, capture_output=True, text=True, timeout=30)
    state = d + f".state{i + 1}.txt"
    with open(state, "w", encoding="utf-8") as f:
        f.write("$ python calc.py\n" + (out.stdout + out.stderr).strip()[-1500:] + "\n")
    return ["@" + os.path.join(d, "calc.py"), "@" + state]


def run_one(model, n, one=False, scripted=False):
    kind = "__one" if one else "__scripted" if scripted else ""
    tag = f"{model.replace(':', '_').replace('/', '_')}__pi{kind}__{n}"
    d = os.path.join(bd.HERE, "runs", tag)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    shutil.copyfile(bd.ORIGINAL, os.path.join(d, "calc.py"))
    sessions = os.path.join(d, ".pi-sessions")
    t0, status = time.time(), "done"
    with open(os.path.join(d, "log.txt"), "w", encoding="utf-8") as log:
        log.write(f"[bench] pi provider {PROVIDER} model {model}\n")
        for i, task in enumerate([bd.ONE_TASK] if one else TASKS):
            log.write(f"\n===== task {i + 1}: {task}\n")
            log.flush()
            cmd = [PI, "-p", "-ne", "-nc", "--provider", PROVIDER, "--model", model,
                   "--session-dir", sessions] + (["--continue"] if i else []) + (state_files(d, i) if scripted else []) + [task]
            if bd.run_tree(cmd, d, log, env=dict(os.environ, PI_OFFLINE="1"), timeout=900,
                           shell=(os.name == "nt")) == "timeout":
                log.write("\n[timeout]\n")
                status = "timeout"
    secs = int(time.time() - t0)
    status = bd.status_of(status, os.path.join(d, "log.txt"))
    p = subprocess.run([sys.executable, "-c", bd.CHECK], cwd=d, capture_output=True, text=True, timeout=60)
    try:
        r = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        r = {"import": "check failed: " + (p.stderr.strip()[-80:] or p.stdout.strip()[-80:])}
    ok = bd.score(r, one)
    line = {"model": model, "agent": "pi/one" if one else "pi/scripted" if scripted else "pi", "run": n, "secs": secs, "status": status,
            "passed": sum(ok.values()), "of": len(ok), "ok": ok, "result": r, "dir": d}
    with open(bd.OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    print(f"{model:32} {line['agent']:9} #{n} {line['passed']}/{line['of']} {secs:4}s {status}  {r}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--one", action="store_true", help="one task for the whole job")
    ap.add_argument("--scripted", action="store_true", help="calc.py and its run output before each task")
    a = ap.parse_args()
    for n in range(1, a.runs + 1):
        run_one(a.model, n, one=a.one, scripted=a.scripted)


if __name__ == "__main__":
    main()
