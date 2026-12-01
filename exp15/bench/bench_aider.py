"""The calc bench through aider: the same four tasks, word for word, one
`aider --message` per task with the chat history restored (each sees the earlier
ones, as pi --continue does). aider's own defaults stay (edit format chosen by aider,
lint after an edit); no test command, no git.

    python bench_aider.py <ollama model> [--runs N] [--one]

Checked with the same CHECK/score as bench_def.py; results go to BENCH_OUT with
agent "aider" / "aider/one".
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import bench_def as bd
from bench_pi import TASKS

AIDER = shutil.which("aider") or "aider"
FLAGS = ["--yes-always", "--no-git", "--no-auto-commits", "--no-show-model-warnings", "--no-check-update",
         "--analytics-disable", "--no-stream", "--no-pretty", "--no-fancy-input", "--no-detect-urls",
         "--encoding", "utf-8", "--restore-chat-history"]


def run_one(model, n, one=False):
    tag = f"{model.replace(':', '_').replace('/', '_')}__aider{'__one' if one else ''}__{n}"
    d = os.path.join(bd.HERE, "runs", tag)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    shutil.copyfile(bd.ORIGINAL, os.path.join(d, "calc.py"))
    # the same context as the 1bcoder runs (8192); kept outside the run folder
    settings = d + ".aider-models.yml"
    with open(settings, "w", encoding="utf-8") as f:
        f.write(f"- name: ollama_chat/{model}\n  extra_params:\n    num_ctx: 8192\n")
    env = dict(os.environ, OLLAMA_API_BASE=bd.HOST, PYTHONIOENCODING="utf-8", NO_COLOR="1")
    t0, status = time.time(), "done"
    with open(os.path.join(d, "log.txt"), "w", encoding="utf-8") as log:
        log.write(f"[bench] aider host {bd.HOST} model {model}\n")
        for i, task in enumerate([bd.ONE_TASK] if one else TASKS):
            log.write(f"\n===== task {i + 1}: {task}\n")
            log.flush()
            cmd = [AIDER, "--model", f"ollama_chat/{model}", "--model-settings-file", settings] + FLAGS + \
                  ["--message", task, "calc.py"]
            if bd.run_tree(cmd, d, log, env=env, timeout=900) == "timeout":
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
    line = {"model": model, "agent": "aider/one" if one else "aider", "run": n, "secs": secs, "status": status,
            "passed": sum(ok.values()), "of": len(ok), "ok": ok, "result": r, "dir": d}
    with open(bd.OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    print(f"{model:32} {line['agent']:9} #{n} {line['passed']}/{line['of']} {secs:4}s {status}  {r}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--one", action="store_true", help="one task for the whole job")
    a = ap.parse_args()
    for n in range(1, a.runs + 1):
        run_one(a.model, n, one=a.one)


if __name__ == "__main__":
    main()
