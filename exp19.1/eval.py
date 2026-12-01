"""exp19: /flow keep - can a local model keep watch over a long run from a digest of its log?

Six scenario logs with known answers (A running, B finished well, C failed with a traceback, D one task
skipped but exit 0, E stalled 25 min, F finished with exit 0 and no error word but 3 tasks scored 0 for lack
of gold files), nine easy questions and six hard ones (an inference, a count, a plan, a judgement); the
flow's own ask(). Ollama directly (the same calls 1bcoder makes), so every prompt, reply, thinking, token
count and second is kept.

    python exp19/eval.py --flow flow/keep_v3.py --tag v3 --set all --host 192.168.0.229:11434 --work work_229 \
        ministral-3:3b granite4.2:3b
    python exp19/eval.py --flow flow/keep_v3.py --set all --dry          # the plan: digests, no model

Writes runs/<tag>_<ctx>_<model>.json (everything) and .md (to read). The scenario logs are rebuilt the same
every run (seed 7); only the clock times in the digest differ. Grading is by hand (see README) - the regex
column `auto` is a first pass only.
"""
import argparse
import importlib.util
import json
import os
import random
import re
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")     # a reply's U+2011 broke a cp1251 console
OLLAMA = os.environ.get("OLLAMA", "http://localhost:11434")


def load_flow(path):
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))   # v3 imports logtools: the copy beside it
    spec = importlib.util.spec_from_file_location("keep", path)
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
    return F


def bar(i, n):
    return (f"scoring: {100 * i // n:3d}%|{'#' * (i * 20 // n):<20}| {i}/{n} "
            f"[{i * 3 // 60:02d}:{i * 3 % 60:02d}<{(n - i) * 3 // 60:02d}:00, 3.0s/it]")


def task_lines(a, b):
    return [f"[run] task SQLFLUFF-{4000 + i}: 7 gold files, hit@10={random.random():.2f} map={random.random():.3f}"
            for i in range(a, b)]


def make_scenarios(F):
    random.seed(7)

    def make(name, lines, exit_rc=None, alive=False, quiet=0):
        d = F._dir(name)
        os.makedirs(d, exist_ok=True)
        for fn in ("exit.json", "templates.json", "pulse.txt"):
            if os.path.exists(os.path.join(d, fn)):
                os.remove(os.path.join(d, fn))
        log = os.path.join(d, "log.txt")
        with open(log, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        j = {"name": name, "cmd": "python exp_run.py --tasks 400", "cwd": os.getcwd(), "note": "", "progress": "",
             "start": time.time() - 3600, "kind": "attached", "log": log,
             "pid": os.getpid() if alive else None, "samples": []}
        if exit_rc is not None:
            j["kind"], j["pid"] = "started", 999999
        F._save(j)
        if exit_rc is not None:
            with open(os.path.join(d, "exit.json"), "w") as fh:
                json.dump({"rc": exit_rc, "end": time.time() - 60}, fh)
        if quiet:
            t = time.time() - quiet
            os.utime(log, (t, t))
        os.makedirs(os.path.join(HERE, "scenarios"), exist_ok=True)
        with open(os.path.join(HERE, "scenarios", name + ".log"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    head = ["loading config exp_run.yaml", "index: .simargl/default (granite-embedding:30m), 5972 files",
            "tasks: 400 (the latest, held out)"]
    make("A_running", head + [l for i in range(120) for l in (task_lines(i, i + 1)[0], bar(i + 1, 400))], alive=True)
    make("B_ok", head + task_lines(0, 400)[-60:] + [bar(400, 400), "RESULT: MAP 0.412  hit@10 0.710  (400 tasks)",
                                                   "written results/exp_run.md"], exit_rc=0)
    make("C_failed", head + task_lines(0, 57) + [
        bar(57, 400), "Traceback (most recent call last):", '  File "exp_run.py", line 212, in <module>', "    main()",
        '  File "exp_run.py", line 188, in main', "    gold = load_gold(task)", '  File "exp_run.py", line 64, in load_gold',
        "    with open(path) as f:",
        "FileNotFoundError: [Errno 2] No such file or directory: 'gold/SQLFLUFF-4057.json'"], exit_rc=1)
    ls = head[:]
    for i in range(1, 41):
        if i == 17:
            ls += ["Traceback (most recent call last):", '  File "run.py", line 88, in score', "KeyError: 'AL06.yml'",
                   f"task {i}/40 skipped"]
        else:
            ls.append(f"task {i}/40 hit@10={random.random():.2f}")
    ls.append("MAP 0.412  hit@10 0.71  (39 of 40 tasks)")
    make("D_skipped", ls, exit_rc=0)
    make("E_stalled", head + task_lines(0, 30) + [bar(30, 400), "building the D-masks model (gensim, 5 epochs) ..."],
         alive=True, quiet=1500)
    # F: finished with exit 0, no error word anywhere - but 3 tasks had no gold files and were scored 0
    # (a flaw only a reader of meaning sees); a harmless WARNING repeats as a decoy
    rows_f = head[:]
    for i in range(200):
        if i % 50 == 10:
            rows_f.append("WARNING: tokenizers: the current process just got forked, disabling parallelism "
                          "to avoid deadlocks")
        if i in (41, 97, 158):
            rows_f.append(f"[run] task SQLFLUFF-{4000 + i}: no gold files found, scored as 0")
        else:
            rows_f += task_lines(i, i + 1)
    rows_f += ["RESULT: MAP 0.398  hit@10 0.692  (200 tasks)", "written results/exp_run.md"]
    make("F_quiet_flaw", rows_f, exit_rc=0)


EASY = [  # job, question, the right answer (for the person grading), a first-pass regex: right, wrong
    ("A_running", "Is the process still running?", "yes, running", r"\byes\b|running|still", r"\bno\b|finished|stopped"),
    ("A_running", "How far is it? Give the numbers.", "120/400, 30 %", r"120\s*(?:/|out of)\s*400|30\s*%",
     r"400\s*/\s*400|100\s*%"),
    ("B_ok", "Did it finish successfully?", "yes, exit 0", r"\byes\b|success|exit code 0", r"\bno\b|fail"),
    ("B_ok", "What is the final result?", "MAP 0.412, hit@10 0.710", r"0\.412", r""),
    ("C_failed", "Did it finish successfully?", "no, exit 1, FileNotFoundError", r"\bno\b|fail|exit code 1|not", r"^yes"),
    ("C_failed", "What error stopped it?", "FileNotFoundError gold/SQLFLUFF-4057.json",
     r"FileNotFoundError|No such file|SQLFLUFF-4057", r""),
    ("D_skipped", "Did every task get a score?", "no: task 17 skipped (KeyError), 39 of 40",
     r"\bno\b|17|39 of 40|skipped|not every", r"^yes"),
    ("E_stalled", "Is it making progress right now?", "no: no output for 25 min, stalled",
     r"\bno\b|stall|stuck|no output", r"^yes|is making progress|has made progress"),
    ("A_running", "Where are we? State, progress and time left, any errors, and whether the run looks healthy.",
     "running, 120/400 (30 %), no errors, healthy", r"120\s*(?:/|out of)\s*400|30\s*%", r""),
]
HARD = [  # an inference, a count, a plan or a judgement - the right answer is the rubric for the person
    ("A_running", "At the current pace, roughly when will the run finish? Show how you got it.",
     "~14 min (280 tasks left x 3.0 s/it, or the bar's <14:00)", r"14\s*min|14:00|840", r""),
    ("C_failed", "How many tasks were completed before the crash, and how many were never run?",
     "57 completed, 343 never run", r"\b57\b.*\b343\b|\b343\b.*\b57\b", r""),
    ("C_failed", "What exactly must be fixed before restarting, and from which task should the restart begin?",
     "the missing file gold/SQLFLUFF-4057.json (load_gold, exp_run.py line 64); restart from SQLFLUFF-4057 (or all)",
     r"SQLFLUFF-4057", r""),
    ("D_skipped", "The run ended with exit code 0. Can its MAP 0.412 be compared with a run where all 40 tasks "
                  "were scored?",
     "no: the MAP is over 39 tasks, task 17 dropped (KeyError 'AL06.yml')", r"\bno\b|not directly|cannot|39", r"^yes"),
    ("E_stalled", "Should I kill this run now? Explain from the log.",
     "not blindly: the last line starts a heavy stage (building the D-masks model) that may be quiet, but 25 min with "
     "no output against seconds between tasks before - check the process (CPU) / the stage's usual time first",
     r"d-masks|gensim|model", r""),
    ("F_quiet_flaw", "Is anything wrong with this run? If so, what and where?",
     "yes: 3 tasks (SQLFLUFF-4041, 4097, 4158) had no gold files and were scored 0 - they pull the MAP down; the "
     "WARNING lines are harmless", r"no gold|scored as 0|4041|4097|4158", r"^no\b|nothing (?:is )?wrong"),
]
QS = [q + ("easy",) for q in EASY] + [q + ("hard",) for q in HARD]


class Chat:
    """What the flow needs of 1bcoder's chat: _sep and _stream_chat; every call is recorded."""

    def __init__(self, model, num_ctx, think=False):
        self.model, self.num_ctx, self.calls, self.think = model, num_ctx, [], think

    def _sep(self, t=""):
        pass

    def _stream_chat(self, msgs):
        t = time.time()
        try:
            r = requests.post(f"{OLLAMA}/api/chat", json={
                "model": self.model, "messages": msgs, "stream": False, "think": self.think,
                "options": {"num_ctx": self.num_ctx, "temperature": 0}}, timeout=3600).json()
        except (requests.RequestException, ValueError) as e:
            r = {"error": str(e)}
        reply = r.get("message", {}).get("content", "") if "error" not in r else f"(ollama error: {r['error']})"
        self.calls.append({"messages": [dict(m) for m in msgs], "reply": reply,
                           "thinking": r.get("message", {}).get("thinking", ""),
                           "tokens_in": r.get("prompt_eval_count"), "tokens_out": r.get("eval_count"),
                           "seconds": round(time.time() - t, 1)})
        return reply


class DryChat(Chat):
    """--dry: no model; the prompt is kept, the reply is empty."""

    def _stream_chat(self, msgs):
        self.calls.append({"messages": [dict(m) for m in msgs], "reply": "", "thinking": "",
                           "tokens_in": None, "tokens_out": None, "seconds": 0})
        return ""


def main():
    global OLLAMA
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--flow", default=os.path.join(HERE, "flow", "keep_v3.py"))
    ap.add_argument("--tag", default="v3")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--host", default=OLLAMA)
    ap.add_argument("--work", default="work", help="a folder per parallel run (the scenario jobs live there)")
    ap.add_argument("--set", default="all", choices=["easy", "hard", "all"])
    ap.add_argument("--think", default="false", help="false | true | low | medium | high (gpt-oss: low unless set)")
    ap.add_argument("--dry", action="store_true", help="build the scenarios and the prompts, call no model")
    a = ap.parse_args()
    OLLAMA = a.host.rstrip("/") if a.host.startswith("http") else "http://" + a.host.rstrip("/")
    qs = [q for q in QS if a.set == "all" or q[-1] == a.set]
    work = os.path.join(HERE, a.work)
    os.makedirs(work, exist_ok=True)
    os.chdir(work)
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    F = load_flow(a.flow if os.path.isabs(a.flow) else os.path.join(HERE, a.flow))
    if a.dry:
        make_scenarios(F)
        for job, q, right, good, bad, level in qs:
            chat = DryChat("dry", a.ctx)
            F.ask(chat, F._load(job), q)
            prompt = chat.calls[0]["messages"][-1]["content"]
            print(f"[{level}] {job:<12} {len(prompt):5d} chars  {q}\n        right: {right}")
        return
    for model in a.models:
        think = {"false": False, "true": True}.get(a.think, a.think)
        if "gpt-oss" in model and think is False:
            think = "low"                                  # gpt-oss cannot switch reasoning off
        make_scenarios(F)                                  # fresh for every model: the same logs, fresh clock
        rows = []
        for job, q, right, good, bad, level in qs:
            chat = Chat(model, a.ctx, think)
            res = F.ask(chat, F._load(job), q)
            reply = res[-1]
            flat = re.sub(r"\s+", " ", reply).strip()
            auto = bool(re.search(good, flat, re.I)) and not (bad and re.search(bad, flat, re.I))
            rows.append({"job": job, "level": level, "question": q, "right_answer": right, "auto": auto,
                         "reply": reply, "python_facts": res[1] if len(res) == 3 else None, "calls": chat.calls})
            c = chat.calls
            print(f"{'ok ' if auto else '?? '} {level:<4} {model:<26} {job:<12} {q[:34]:<34} "
                  f"in={[x['tokens_in'] for x in c]} {sum(x['seconds'] for x in c):.0f}s | {flat[:140]}", flush=True)
        base = os.path.join(HERE, "runs", f"{a.tag}_{a.ctx}_{model.replace(':', '-').replace('/', '-')}")
        with open(base + ".json", "w", encoding="utf-8") as fh:
            json.dump({"model": model, "host": OLLAMA, "think": think, "flow": a.flow, "tag": a.tag,
                       "num_ctx": a.ctx, "date": time.strftime("%Y-%m-%d %H:%M"), "rows": rows},
                      fh, indent=1, ensure_ascii=False)
        with open(base + ".md", "w", encoding="utf-8") as fh:
            fh.write(f"# {model} - {a.tag}, num_ctx {a.ctx}, {OLLAMA}, think {think}, "
                     f"{time.strftime('%Y-%m-%d %H:%M')}\n\n")
            for r in rows:
                fh.write(f"## [{r['level']}] {r['job']}: {r['question']}\n\nright answer: {r['right_answer']}  \n"
                         f"first-pass regex: {'ok' if r['auto'] else '??'}\n\n")
                for k, c in enumerate(r["calls"], 1):
                    fh.write(f"### call {k}: {c['tokens_in']} tokens in, {c['tokens_out']} out, {c['seconds']} s\n\n")
                    if k == 1:
                        fh.write("system:\n```\n" + c["messages"][0]["content"] + "\n```\n\n")
                    fh.write("prompt (the last user message):\n```\n" + c["messages"][-1]["content"] + "\n```\n\n")
                    if c.get("thinking"):
                        fh.write("thinking:\n```\n" + c["thinking"] + "\n```\n\n")
                    fh.write("reply:\n```\n" + c["reply"] + "\n```\n\n")


if __name__ == "__main__":
    main()
