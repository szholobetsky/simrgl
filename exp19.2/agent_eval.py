"""exp19.2: the agent keep_process (1bcoder) on exp19's scenarios and questions.

exp19 / exp19.1 measured /flow keep (one call over a digest, for the weak models). Here a model may search: the agent
keep_process reads the job with /flow keep status, /drain, /tail, /grep, /readln and answers. The same six
scenario logs and fifteen questions as exp19.1 (imported from ../exp19.1/eval.py), so flow and agent compare.

Each question is one real 1bcoder run (the clone's chat.py, --scriptapply), in a work folder that holds the
scenario jobs (.1bcoder/keep/), the flow, the agent file and the /drain alias. The scenarios are rebuilt before
every question, with this script's own pid as the live process of A and E (so they are RUNNING while the agent
reads them). Everything 1bcoder prints is kept: runs/<model>/<nn>_<job>.txt; runs/<model>.json sums up.

    python exp19.2/agent_eval.py --host 192.168.0.229:11434 --work work_229 ministral-3:3b qwen2.5-coder:7b-instruct
    python exp19.2/agent_eval.py --dry                       # the scripts it would run, no model

Grading by hand from the transcripts (the agent's last reply, the tools it used).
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

HERE = os.path.dirname(os.path.abspath(__file__))
EXP19 = os.path.join(os.path.dirname(HERE), "exp19.1")       # the scenarios and the 15 questions
BCODER = os.environ.get("BCODER", r"C:\Projects\1bcoder")


def load(path, name):
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def prepare(work):
    """The work folder: the flow and the agent as in the clone, the /drain alias."""
    for sub in ("flows", "agents", "scripts"):
        os.makedirs(os.path.join(work, ".1bcoder", sub), exist_ok=True)
    shutil.copy(os.path.join(BCODER, "_bcoder_data", "flows", "keep.py"), os.path.join(work, ".1bcoder", "flows"))
    shutil.copy(os.path.join(BCODER, "_bcoder_data", "agents", "keep_process.txt"),
                os.path.join(work, ".1bcoder", "agents"))
    with open(os.path.join(work, ".1bcoder", "aliases.txt"), "w", encoding="utf-8") as fh:
        fh.write("/drain       = /flow keep drain {{args}}\n")


def script(job, question, ctx, think, guard=False):
    return "\n".join([
        f"/ctx {ctx}",
        f"/param think {think}",
        "/param timeout 300",          # a socket read (the first token included); 1800 before 2026-11-17 evening
        "/param num_predict 1500",      # a reply's cap: qwen3:1.7b looped 1 h 47 min on ACTION lines (q06, 17:49)
    ] + ([
        "/param loopcheck 2000",        # --guard (1bcoder, 2026-11-17): stop a reply repeating itself
        "/param token_timeout 10",      # --guard: once a reply has begun, at most 10 s for the next token
    ] if guard else []) + [
        f"/agent keep_process Job {job}: {question}",
    ]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--host", default="localhost:11434")
    ap.add_argument("--work", default="work")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--set", default="all", choices=["easy", "hard", "all"])
    ap.add_argument("--think", default="false")
    ap.add_argument("--only", default="", help="question numbers to run, e.g. 7,14,15 (1-based)")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds a question may take (1800 = the runs so far)")
    ap.add_argument("--guard", action="store_true", help="1bcoder's loopcheck 2000 + token_timeout 10")
    ap.add_argument("--run", default="", help="a name for this run: runs/<model>__<run>/ and runs/<model>__<run>.json")
    a = ap.parse_args()
    host = a.host if a.host.startswith("http") else "http://" + a.host
    E = load(os.path.join(EXP19, "eval.py"), "exp19_eval")
    F = load(os.path.join(BCODER, "_bcoder_data", "flows", "keep.py"), "keep")
    qs = [q for q in E.QS if a.set == "all" or q[-1] == a.set]
    numbered = list(enumerate(qs, 1))
    if a.only:
        keep = {int(x) for x in a.only.split(",")}
        numbered = [(n, q) for n, q in numbered if n in keep]
    work = os.path.join(HERE, a.work)
    os.makedirs(work, exist_ok=True)
    prepare(work)
    os.chdir(work)
    if a.dry:
        for n, (job, q, right, good, bad, level) in numbered:
            print(f"--- {n:02d} [{level}] {job}\n{script(job, q, a.ctx, a.think, a.guard)}    right: {right}")
        return
    env = dict(os.environ, PYTHONIOENCODING="utf-8", BOYAN_PROGRESS="0", MAGURA_PROGRESS="0")
    for model in a.models:
        think = "low" if ("gpt-oss" in model and a.think == "false") else a.think
        tag = model.replace(":", "-").replace("/", "-") + (f"__{a.run}" if a.run else "")
        out_dir = os.path.join(HERE, "runs", tag)
        os.makedirs(out_dir, exist_ok=True)
        rows = []
        for n, (job, q, right, good, bad, level) in numbered:
            E.make_scenarios(F)                            # fresh clock; A and E alive = this process
            name = f"q{n:02d}.txt"
            with open(os.path.join(work, ".1bcoder", "scripts", name), "w", encoding="utf-8") as fh:
                fh.write(script(job, q, a.ctx, think, a.guard))
            t = time.time()
            try:
                p = subprocess.run([sys.executable, os.path.join(BCODER, "chat.py"), "--host", host, "--model", model,
                                    "--scriptapply", name], cwd=work, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=a.timeout, env=env)
                out = (p.stdout or "") + ("\n[stderr]\n" + p.stderr if p.stderr.strip() else "")
            except subprocess.TimeoutExpired as e:
                out = (e.stdout or "") if isinstance(e.stdout, str) else ""
                out += "\n[agent_eval] TIMEOUT after 1800 s"
            secs = round(time.time() - t, 1)
            path = os.path.join(out_dir, f"{n:02d}_{job}.txt")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(f"# {model} @ {host}, ctx {a.ctx}, think {think}, guard {a.guard}, run {a.run or '-'}\n"
                         f"# [{level}] {job}: {q}\n"
                         f"# right answer: {right}\n# {secs} s\n\n{out}")
            actions = re.findall(r"^\s*ACTION:\s*(/\S+(?: \S+)?)", out, re.M)
            rows.append({"n": n, "job": job, "level": level, "question": q, "right_answer": right,
                         "seconds": secs, "actions": actions, "transcript": os.path.relpath(path, HERE)})
            print(f"{n:02d} [{level}] {model:<26} {job:<12} {secs:6.0f}s  actions={len(actions)} "
                  f"{' '.join(x.split()[0] for x in actions)[:80]}", flush=True)
        with open(os.path.join(HERE, "runs", f"{tag}.json"), "w",
                  encoding="utf-8") as fh:
            json.dump({"model": model, "run": a.run, "guard": a.guard, "host": host, "ctx": a.ctx, "think": think,
                       "date": time.strftime("%Y-%m-%d %H:%M"), "rows": rows}, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
