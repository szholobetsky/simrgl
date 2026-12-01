"""exp15 queue: one Python process, one model at a time on one Ollama, thinking off.

    python run_queue.py <phase>        # prose | prose_nogate | duel | calc
    python run_queue.py <phase> --dry  # what would run, nothing started

- queue.lock holds this process's PID: a second queue refuses to start while it lives
  (`sh queue.sh` outlived TaskStop and ran a second queue beside the next one);
- before each model the host must have nothing loaded but that model (/api/ps),
  after it the model is unloaded (keep_alive 0);
- each step is a child process; an interrupt kills its whole tree;
- every phase writes its own results_<phase>.jsonl (BENCH_OUT).
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

from bench_def import HOST, kill_tree

HERE = os.path.dirname(os.path.abspath(__file__))
LOCK = os.path.join(HERE, "queue.lock")
RUNS = ["--runs", "3"]
P = ["--param", "num_predict=3000", "--param", "think=false"]
VENDORS = ["ministral-3:3b", "qwen3.5:2b", "granite4.1:3b", "lfm3:1.7b", "qwen2.5:3b"]
PROSE = ["gemma3:1b", "lfm2.5:8b"] + VENDORS

# phase -> [(label, model, argv)]
PHASES = {
    "prose": [("prose", m, ["bench_story.py", m] + RUNS) for m in PROSE],
    "prose_nogate": [("prose nogate", m, ["bench_story.py", m, "--nogate"] + RUNS) for m in PROSE],
    "duel": [
        ("1bcoder steps", "granite4.1:3b", ["bench_def.py", "granite4.1:3b", "--agents", "codex"] + RUNS + P),
        ("1bcoder one", "granite4.1:3b", ["bench_def.py", "granite4.1:3b", "--agents", "codex", "--one"] + RUNS + P),
        ("pi steps", "granite4.1:3b", ["bench_pi.py", "granite4.1:3b"] + RUNS),
        ("pi one", "granite4.1:3b", ["bench_pi.py", "granite4.1:3b", "--one"] + RUNS),
    ],
    "calc": [("1bcoder steps", m, ["bench_def.py", m, "--agents", "codex"] + RUNS + P) for m in VENDORS],
    "control": [
        ("1bcoder bare", "granite4.1:3b", ["bench_def.py", "granite4.1:3b", "--agents", "codex", "--bare"] + RUNS + P),
        ("pi scripted", "granite4.1:3b", ["bench_pi.py", "granite4.1:3b", "--scripted"] + RUNS),
    ],
    # granite first (the duel model), then the other vendors; each: steps, then one task
    "aider": [s for m in ["granite4.1:3b"] + [v for v in VENDORS if v != "granite4.1:3b"]
              for s in (("aider steps", m, ["bench_aider.py", m] + RUNS),
                        ("aider one", m, ["bench_aider.py", m, "--one"] + RUNS))],
    "calc_one":[("1bcoder one", m, ["bench_def.py", m, "--agents", "codex", "--one"] + RUNS + P) for m in VENDORS],
}


def api(path, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(HOST + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def pid_alive(pid):
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def take_lock():
    if os.path.exists(LOCK):
        old = int(open(LOCK).read().strip() or 0)
        if old and pid_alive(old):
            sys.exit(f"another queue is running (PID {old}); stop it first")
    with open(LOCK, "w") as f:
        f.write(str(os.getpid()))


def loaded():
    return [m["name"] for m in api("/api/ps").get("models", [])]


def wait_idle(model):
    """Nothing but `model` may be loaded on the host; wait (and say so) while it is."""
    while True:
        other = [m for m in loaded() if m != model]
        if not other:
            return
        print(f"   host busy with {other}, waiting", flush=True)
        time.sleep(30)


def unload(model):
    try:
        api("/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
    except Exception as e:
        print(f"   unload {model}: {e}", flush=True)


DEADLINE = os.path.join(HERE, "deadline.txt")  # "HH:MM": no step starts after it, a running one is killed


def past_deadline():
    try:
        hh, mm = open(DEADLINE).read().strip().split(":")
    except (OSError, ValueError):
        return False
    now = time.localtime()
    return (now.tm_hour, now.tm_min) >= (int(hh), int(mm))


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in PHASES:
        sys.exit(f"usage: python run_queue.py <{'|'.join(PHASES)}> [--dry]")
    phase, dry = sys.argv[1], "--dry" in sys.argv
    steps = PHASES[phase]
    have = {m["name"] for m in api("/api/tags")["models"]}
    missing = sorted({m for _, m, _ in steps if m not in have})
    print(f"== {phase} on {HOST}: {len(steps)} steps" + (f"; NOT on the host (skipped): {missing}" if missing else ""),
          flush=True)
    if dry:
        for label, model, argv in steps:
            print(f"   {label:14} {model:16} {' '.join(argv)}" + ("   [missing]" if model in missing else ""))
        return
    take_lock()
    env = dict(os.environ, BENCH_HOST=HOST, BENCH_OUT=f"results_{phase}.jsonl")
    try:
        for label, model, argv in steps:
            if model in missing:
                continue
            if past_deadline():
                print(f"== deadline reached, not starting: {label} {model}", flush=True)
                continue
            wait_idle(model)
            print(f"== {label} {model}", flush=True)
            t0 = time.time()
            p = subprocess.Popen([sys.executable] + argv, cwd=HERE, env=env)
            try:
                while p.poll() is None:
                    if past_deadline():
                        kill_tree(p.pid)
                        print(f"== deadline reached, killed: {label} {model} (its last run is incomplete)", flush=True)
                        break
                    time.sleep(5)
            except BaseException:
                kill_tree(p.pid)
                raise
            unload(model)
            print(f"== {label} {model}: {int(time.time() - t0)}s, exit {p.returncode}", flush=True)
        print("== queue done", flush=True)
    finally:
        os.remove(LOCK)


if __name__ == "__main__":
    main()
