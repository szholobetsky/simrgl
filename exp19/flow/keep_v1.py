"""keep — keep a long process: launch it in the background, ask where it is, a small model reads the log for you.

    /flow keep start <name> [--note "what this run should do"] [--progress REGEX] -- <command>
    /flow keep attach <name> <log file> [--pid N] [--note "..."]     a process started elsewhere
    /flow keep list                                                   every job: state, progress, last write
    /flow keep status [name]                                          the digest, no model
    /flow keep [ask] [name] [question]                                the model answers from the digest
    /flow keep tail [name] [N]        /flow keep grep [name] <regex>  plain reading, no model
    /flow keep watch [name] [--every S] [--stall S]                   quiet until it ends / errs / stalls,
                                                                      then the model says what happened
    /flow keep stop <name> [-y]                                       kills the process tree (asks first)

name: a job's name, `last` (default) = the newest. A job lives in .1bcoder/keep/<name>/: job.json (command,
folder, note, pid), log.txt (stdout + stderr, PYTHONUNBUFFERED=1), exit.json (exit code, written when the
command ends). The process is detached: it goes on after 1bcoder is closed.

Python watches, the model reads. Python finds the facts (alive? exit code, log size, seconds since the last
write, the last `N/M` progress and the rate between two looks, error lines: Traceback, Error, FAILED,
Killed, out of memory) and puts them into a short digest; the model gets only the digest and the question,
and may ask for more with one line - GREP <regex> | TAIL <n> | LINES <a>-<b> - which Python runs (<= 3
times, `--steps N`). So a 4k-context model can keep a log of any size.

    /flow keep start exp17_9 --note "100 tasks x 3 query kinds, ~40 min" -- python exp17.9/run.py
    /flow keep                          -> RUNNING 1h 2m, progress 212/300 (71 %), ~25 min left, 0 errors ...
    /flow keep ask did any task fail?   -> the model runs GREP fail|error, answers with line numbers
"""
import json
import os
import re
import subprocess
import sys
import time

KEEP_DIR = os.path.join(".1bcoder", "keep")
ERRORS = (r"Traceback \(most recent call last\)|\b\w*(?:Error|Exception)\b:|\bFAILED\b|\bfatal\b|"
          r"\bKilled\b|out of memory|\bOOM\b|Segmentation fault|panic:")
PROGRESS = r"(?<![\d/.:-])(\d+)\s*/\s*(\d+)(?![\d/.:-])"     # 140/400, [3/8]; not 2026/11/17 or 1.5/2
TAIL = 25
STEPS = 3
STALL = 600
EVERY = 60
SYSTEM = ("You keep watch over a long-running process for a person. You see a digest of its log. Answer the "
          "question from what the log shows, and quote the log lines (with their numbers) your answer rests "
          "on - never a bare yes or no. Look at the error lines and at the last lines; if a note says what the "
          "run should do, check the log against it. Say plainly when the log does not show something. "
          "If you need more of the log, reply with ONE line only: GREP <regex>  or  TAIL <n>  or  LINES <a>-<b>.")
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


# ── jobs on disk ─────────────────────────────────────────────────────────────

def _dir(name):
    return os.path.join(KEEP_DIR, name)


def _jobs():
    """Every job, newest first."""
    if not os.path.isdir(KEEP_DIR):
        return []
    out = []
    for n in os.listdir(KEEP_DIR):
        j = _load(n)
        if j:
            out.append(j)
    return sorted(out, key=lambda j: j.get("start", 0), reverse=True)


def _load(name):
    try:
        with open(os.path.join(_dir(name), "job.json"), encoding="utf-8") as f:
            j = json.load(f)
    except (OSError, ValueError):
        return None
    j["name"] = name
    try:
        with open(os.path.join(_dir(name), "exit.json"), encoding="utf-8") as f:
            j["exit"] = json.load(f)
    except (OSError, ValueError):
        j["exit"] = None
    return j


def _save(j):
    os.makedirs(_dir(j["name"]), exist_ok=True)
    with open(os.path.join(_dir(j["name"]), "job.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in j.items() if k not in ("name", "exit")}, f, indent=1)


def _resolve(name):
    """A job by name, or the newest for '' / 'last'; None with a message when there is none."""
    if name and name != "last":
        j = _load(name)
        if not j:
            print(f"[keep] no job '{name}' - /flow keep list")
        return j
    js = _jobs()
    if not js:
        print("[keep] no jobs yet - /flow keep start <name> -- <command>  or  /flow keep attach <name> <log>")
        return None
    return js[0]


def _log_path(j):
    return j.get("log") or os.path.join(_dir(j["name"]), "log.txt")


# ── the process ──────────────────────────────────────────────────────────────

# Runs detached: starts the command, logs it, writes exit.json when it ends.
WRAPPER = r'''
import json, os, subprocess, sys, time
job = sys.argv[1]
with open(os.path.join(job, "job.json"), encoding="utf-8") as f:
    cfg = json.load(f)
log = open(os.path.join(job, "log.txt"), "ab", buffering=0)
env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
try:
    p = subprocess.Popen(cfg["cmd"], shell=True, cwd=cfg["cwd"], stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, env=env, **kw)
    rc = p.wait()
except Exception as e:
    log.write(("[keep] could not start: %s\n" % e).encode("utf-8"))
    rc = -1
with open(os.path.join(job, "exit.json"), "w", encoding="utf-8") as f:
    json.dump({"rc": rc, "end": time.time()}, f)
'''


def _alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259                # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _start(name, cmd, note="", progress=""):
    if _load(name):
        print(f"[keep] job '{name}' exists - another name, or look at it: /flow keep {name}")
        return None
    j = {"name": name, "cmd": cmd, "cwd": os.getcwd(), "note": note, "progress": progress,
         "start": time.time(), "kind": "started", "samples": []}
    _save(j)
    open(os.path.join(_dir(name), "log.txt"), "wb").close()
    if os.name == "nt":
        kw = {"creationflags": 0x08000000 | 0x00000200}     # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
    else:
        kw = {"start_new_session": True}
    p = subprocess.Popen([sys.executable, "-c", WRAPPER, os.path.abspath(_dir(name))],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
    j["pid"] = p.pid
    _save(j)
    return j


def _stop(j):
    pid = j.get("pid")
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        import signal
        try:
            os.killpg(os.getpgid(int(pid)), signal.SIGTERM)
        except (OSError, ProcessLookupError):
            pass
    if j.get("kind") == "started" and not j.get("exit"):
        with open(os.path.join(_dir(j["name"]), "exit.json"), "w", encoding="utf-8") as f:
            json.dump({"rc": None, "end": time.time(), "stopped": True}, f)


def _state(j):
    """RUNNING / FINISHED / FAILED / STOPPED / GONE / UNKNOWN, and a few words."""
    e = j.get("exit")
    if e:
        took = _dur(e["end"] - j["start"])
        if e.get("stopped"):
            return "STOPPED", f"stopped by /flow keep stop after {took}"
        return ("FINISHED" if e["rc"] == 0 else "FAILED"), f"exit code {e['rc']} after {took}, {_ago(e['end'])}"
    if _alive(j.get("pid")):
        return "RUNNING", f"pid {j['pid']}, {_dur(time.time() - j['start'])} so far"
    if j.get("kind") == "attached" and not j.get("pid"):
        return "UNKNOWN", "attached log, no pid given - only the log tells"
    return "GONE", "the process is not running and left no exit code (killed, closed, or the machine restarted)"


# ── the log ──────────────────────────────────────────────────────────────────

def _lines(path):
    """The log as lines: ANSI codes out, a progress bar's \\r rewrites -> its last state."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError:
        return []
    text = ANSI.sub("", raw.decode("utf-8", errors="replace"))
    rows = text.split("\n")
    if rows and rows[-1] == "":
        rows.pop()
    return [next((seg.rstrip() for seg in reversed(l.split("\r")) if seg.strip()), "") for l in rows]


def _squeeze(numbered):
    """[(n, line)] -> text; a run of identical lines shown once with its count."""
    out, prev, rep = [], None, 0
    for n, l in numbered:
        if l == prev:
            rep += 1
            continue
        if rep:
            out.append(f"       (the line above x{rep + 1})")
        out.append(f"{n:6d}  {l[:300]}")
        prev, rep = l, 0
    if rep:
        out.append(f"       (the line above x{rep + 1})")
    return "\n".join(out)


def _tail(lines, n):
    start = max(0, len(lines) - n)
    return _squeeze([(i + 1, lines[i]) for i in range(start, len(lines))])


def _grep(lines, pattern, limit=30):
    try:
        rx = re.compile(pattern, re.I)
    except re.error as e:
        return f"(bad regex: {e})", 0
    hits = [(i + 1, l) for i, l in enumerate(lines) if rx.search(l)]
    shown = hits[-limit:]
    head = f"{len(hits)} line(s) match /{pattern}/" + (f", the last {limit}:" if len(hits) > limit else ":")
    return head + ("\n" + _squeeze(shown) if shown else ""), len(hits)


def _span(lines, a, b):
    a, b = max(1, a), min(len(lines), b, a + 59)
    return _squeeze([(i, lines[i - 1]) for i in range(a, b + 1)])


def _progress(lines, j):
    """(done, total, line no, line) of the last progress mark in the last 200 lines, or None."""
    rx = re.compile(j.get("progress") or PROGRESS)
    for i in range(len(lines) - 1, max(-1, len(lines) - 201), -1):
        for m in reversed(list(rx.finditer(lines[i]))):
            try:
                done, total = int(m.group(1)), int(m.group(2))
            except (IndexError, ValueError):
                continue
            if 0 <= done <= total and total > 1:
                return done, total, i + 1, lines[i].strip()
    return None


def _errors(lines):
    rx = re.compile(ERRORS)
    return [(i + 1, l) for i, l in enumerate(lines) if rx.search(l)]


# ── the digest ───────────────────────────────────────────────────────────────

def _dur(s):
    s = int(max(0, s))
    if s < 90:
        return f"{s} s"
    if s < 5400:
        return f"{s // 60} min"
    return f"{s // 3600} h {s % 3600 // 60} min"


def _ago(t):
    return _dur(time.time() - t) + " ago"


def facts(j, tail=TAIL, stall=STALL, sample=True):
    """Everything Python can tell about a job, as a dict (also the digest's source)."""
    path = _log_path(j)
    lines = _lines(path)
    state, why = _state(j)
    f = {"name": j["name"], "state": state, "why": why, "cmd": j.get("cmd", ""), "cwd": j.get("cwd", ""),
         "note": j.get("note", ""), "log": path, "lines": len(lines), "tail": _tail(lines, tail)}
    try:
        st = os.stat(path)
        f["size"], f["quiet"] = st.st_size, time.time() - st.st_mtime
    except OSError:
        f["size"], f["quiet"] = 0, None
    f["stalled"] = state in ("RUNNING", "UNKNOWN") and f["quiet"] is not None and f["quiet"] > stall
    p = _progress(lines, j)
    f["progress"] = p
    f["eta"] = None
    if p:
        now = time.time()
        smp = [s for s in j.get("samples", []) if s[2] == p[1]]      # looks at the same total only
        if smp and p[0] > smp[0][1] and now > smp[0][0]:
            rate = (p[0] - smp[0][1]) / (now - smp[0][0])
            f["eta"] = (p[1] - p[0]) / rate if rate > 0 else None
            f["rate"] = rate * 60
        if sample and state == "RUNNING" and (not smp or smp[-1][1] != p[0]):
            j.setdefault("samples", []).append([now, p[0], p[1]])
            j["samples"] = j["samples"][-20:]
            _save(j)
    f["errors"] = _errors(lines)
    f["head"] = _squeeze([(i + 1, lines[i]) for i in range(min(3, len(lines)))]) if len(lines) > tail else ""
    near = sorted({k for n, _ in f["errors"][-6:] for k in (n - 1, n, n + 1) if 1 <= k <= len(lines)})
    f["error_ctx"] = _squeeze([(k, lines[k - 1]) for k in near])        # each error with a line around it
    return f, lines


def digest(f, max_errors=6):
    out = [f"JOB {f['name']}: {f['state']} - {f['why']}",
           f"command: {f['cmd']}" if f["cmd"] else "",
           f"folder: {f['cwd']}" if f["cwd"] else "",
           f"note (what the run should do): {f['note']}" if f["note"] else ""]
    quiet = f", last write {_dur(f['quiet'])} ago" if f["quiet"] is not None else ", no log file yet"
    out.append(f"log: {f['log']} - {f['lines']} lines, {f['size'] // 1024} KB{quiet}")
    if f["stalled"]:
        out.append(f"STALLED? no output for {_dur(f['quiet'])} while running")
    p = f["progress"]
    if p:
        line = f"progress: {p[0]}/{p[1]} ({100 * p[0] // p[1]} %) at line {p[2]}: {p[3][:160]}"
        if f.get("eta"):
            line += f" - {f['rate']:.1f}/min, ~{_dur(f['eta'])} left"
        out.append(line)
    else:
        out.append("progress: no N/M mark in the last 200 lines")
    if f.get("head"):
        out.append(f"first lines:\n{f['head']}")
    out.append(f"last lines:\n{f['tail'] or '(empty)'}")
    errs = f["errors"]                                     # last: nearest the question (small models read the end)
    if errs:
        out.append(f"error-like lines: {len(errs)}" + (f", the last {max_errors}" if len(errs) > max_errors else "")
                   + ", each with the lines around it:")
        out.append(f.get("error_ctx") or _squeeze(errs[-max_errors:]))
    else:
        out.append("error-like lines: none")
    return "\n".join(l for l in out if l)


def card(f):
    """One line for `list` and `watch`."""
    p = f["progress"]
    pr = f" {p[0]}/{p[1]}" if p else ""
    eta = f" ~{_dur(f['eta'])} left" if f.get("eta") else ""
    q = f", quiet {_dur(f['quiet'])}" if f["quiet"] is not None else ""
    st = " STALLED?" if f["stalled"] else ""
    return f"{f['name']:<20} {f['state']:<8}{st}{pr}{eta}  {len(f['errors'])} err{q}  - {f['cmd'][:60]}"


# ── the model ────────────────────────────────────────────────────────────────

def _request(reply):
    """GREP x / TAIL n / LINES a-b on a line of its own -> (kind, arg), else None."""
    for l in reply.splitlines():
        m = re.match(r"\s*(?:ACTION:\s*)?(GREP|TAIL|LINES)\s+(.+?)\s*$", l)
        if m:
            return m.group(1), m.group(2).strip().strip("`'\"/")
    return None


def ask(chat, j, question, steps=STEPS, tail=TAIL):
    f, lines = facts(j, tail)
    budget = max(2000, int(getattr(chat, "num_ctx", 4096) * 2.2))   # chars of the log the model may see
    text = digest(f)
    if len(text) > budget:
        text = text[-budget:]
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{text}\n\nQuestion: {question}"}]
    reply = ""
    for step in range(steps + 1):
        chat._sep("keep" if step == 0 else f"keep: step {step + 1}")
        reply = re.sub(r"<think>.*?</think>", "", chat._stream_chat(msgs) or "", flags=re.S).strip()
        req = _request(reply) if step < steps else None
        if not req:
            break
        kind, arg = req
        if kind == "GREP":
            more, _ = _grep(lines, arg)
        elif kind == "TAIL":
            more = _tail(lines, min(int(re.sub(r"\D", "", arg) or TAIL), 80))
        else:
            m = re.match(r"(\d+)\s*[--:]\s*(\d+)", arg)
            more = _span(lines, int(m.group(1)), int(m.group(2))) if m else "(LINES needs <a>-<b>)"
        more = more[: budget // 2]
        print(f"-> {kind} {arg}\n{more}")
        msgs += [{"role": "assistant", "content": reply},
                 {"role": "user", "content": f"{kind} {arg}:\n{more}\n\nNow answer the question: {question}"
                                             + ("" if step + 1 < steps else " (no more log requests)")}]
    return f, reply


# ── the command ──────────────────────────────────────────────────────────────

def _opt(args, name, flag=False):
    """Take --name VALUE (or a bare --name) out of args -> (value, rest)."""
    if flag:
        m = re.search(rf"(?:^|\s){name}(?=\s|$)", args)
        return (bool(m), args[:m.start()] + args[m.end():] if m else args)
    m = re.search(rf"(?:^|\s){name}\s+(\"[^\"]*\"|'[^']*'|\S+)", args)
    if not m:
        return None, args
    return m.group(1).strip("\"'"), args[:m.start()] + args[m.end():]


def _out(chat, text, ctx=True):
    if getattr(chat, "_in_agent", False):
        return text
    if ctx:
        chat.messages.append({"role": "user", "content": text})
    return None


def run(chat, args: str):
    args = args.strip()
    cmd_part = ""
    if " -- " in f" {args} ":
        args, _, cmd_part = f" {args} ".partition(" -- ")
        args, cmd_part = args.strip(), cmd_part.strip()
    every, args = _opt(args, "--every")
    stall, args = _opt(args, "--stall")
    steps, args = _opt(args, "--steps")
    note, args = _opt(args, "--note")
    prog, args = _opt(args, "--progress")
    pid, args = _opt(args, "--pid")
    yes, args = _opt(args, "-y", flag=True)
    stall = int(stall) if stall else STALL
    steps = int(steps) if steps else STEPS
    words = args.split()
    sub = words[0] if words else "ask"
    rest = words[1:]
    known = {"start", "attach", "list", "status", "ask", "tail", "grep", "watch", "stop"}
    if sub not in known:                                   # /flow keep [name] [question]
        sub, rest = "ask", words

    if sub == "start":
        if not rest or not cmd_part:
            print("NOT DONE - WRONG COMMAND FORMAT\nusage: /flow keep start <name> [--note \"...\"] -- <command>")
            return
        j = _start(rest[0], cmd_part, note or "", prog or "")
        if j:
            print(f"[keep] started '{j['name']}' (pid {j['pid']}) in {j['cwd']}\n"
                  f"       log: {_log_path(j)}\n       look: /flow keep {j['name']}   watch: /flow keep watch {j['name']}")
            return _out(chat, f"[keep] started job '{j['name']}': {cmd_part}" + (f" - {note}" if note else ""))
        return

    if sub == "attach":
        if len(rest) < 2:
            print("NOT DONE - WRONG COMMAND FORMAT\nusage: /flow keep attach <name> <log file> [--pid N] [--note \"...\"]")
            return
        name, log = rest[0], " ".join(rest[1:]).strip("\"'")
        if _load(name):
            print(f"[keep] job '{name}' exists")
            return
        if not os.path.isfile(log):
            print(f"[keep] no such log file: {log}")
            return
        _save({"name": name, "cmd": cmd_part, "cwd": os.getcwd(), "note": note or "", "progress": prog or "",
               "start": os.path.getctime(log), "kind": "attached", "log": os.path.abspath(log),
               "pid": int(pid) if pid else None, "samples": []})
        print(f"[keep] attached '{name}' -> {os.path.abspath(log)}" + (f" (pid {pid})" if pid else " (no pid)"))
        return

    if sub == "list":
        js = _jobs()
        if not js:
            print("[keep] no jobs yet - /flow keep start <name> -- <command>")
            return
        for j in js:
            print(card(facts(j, tail=0)[0]))
        return

    if sub == "stop":                                      # stop names its job, never 'the newest'
        if not rest:
            print("NOT DONE - WRONG COMMAND FORMAT\nusage: /flow keep stop <name> [-y]")
            return
        j = _resolve(rest[0])
    else:                                                  # a first word that names a job is the job
        j = _resolve(rest[0] if rest and _load(rest[0]) else "last")
    if not j:
        return
    if rest and rest[0] == j["name"]:
        rest = rest[1:]

    if sub == "status":
        text = digest(facts(j)[0])
        chat._sep("keep")
        print(text)
        return _out(chat, f"[keep status]\n{text}")

    if sub == "tail":
        n = int(rest[0]) if rest and rest[0].isdigit() else 50
        print(_tail(_lines(_log_path(j)), n) or "(empty log)")
        return

    if sub == "grep":
        if not rest:
            print("NOT DONE - WRONG COMMAND FORMAT\nusage: /flow keep grep [name] <regex>")
            return
        print(_grep(_lines(_log_path(j)), " ".join(rest).strip("\"'"), limit=60)[0])
        return

    if sub == "stop":
        state, _ = _state(j)
        if state != "RUNNING":
            print(f"[keep] '{j['name']}' is {state}, nothing to stop")
            return
        if getattr(chat, "_in_agent", False):
            print("[keep] an agent does not stop jobs - the person does: /flow keep stop " + j["name"])
            return
        if not yes and input(f"kill '{j['name']}' (pid {j['pid']}) and its children? [y/N] ").strip().lower() != "y":
            print("[keep] not stopped")
            return
        _stop(j)
        print(f"[keep] stopped '{j['name']}'")
        return

    if sub == "watch":
        if getattr(chat, "_in_agent", False):
            print("[keep] watch blocks - an agent asks /flow keep status instead")
            return
        every_s = int(every) if every else EVERY
        print(f"[keep] watching '{j['name']}' every {every_s} s (Ctrl+C stops watching, not the job)")
        f0, _ = facts(j, tail=0, stall=stall)
        n_err, event, last = len(f0["errors"]), None, ""
        try:
            while True:
                j = _load(j["name"]) or j
                f, _ = facts(j, tail=0, stall=stall)
                line = card(f)
                if line != last:
                    print(time.strftime("%H:%M ") + line)
                    last = line
                if f["state"] not in ("RUNNING", "UNKNOWN"):
                    event = f"The job ended: {f['state']} ({f['why']}). Did it do what it should, and what is the result?"
                elif len(f["errors"]) > n_err:
                    event = f"{len(f['errors']) - n_err} new error-like line(s) appeared. Is the run in trouble?"
                elif f["stalled"]:
                    event = f"No output for {_dur(f['quiet'])}. Is it stuck, or just in a quiet stage?"
                if event:
                    break
                time.sleep(every_s)
        except KeyboardInterrupt:
            print("\n[keep] stopped watching (the job goes on)")
            return
        question = event
    else:
        question = " ".join(rest).strip() or ("Where are we? State, progress and time left, any errors, "
                                              "and whether the run looks healthy.")

    f, reply = ask(chat, j, question, steps=steps)
    text = f"[keep {j['name']}] {question}\n{card(f)}\n{reply}"
    return _out(chat, text)
