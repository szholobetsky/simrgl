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

Python watches, the model reads. Python finds the facts (alive? exit code, the time of the last write, the
last `N/M` progress and the rate between two looks -> time left, error lines: Traceback, Error, FAILED,
Killed, out of memory) and the log's structure (Drain-lite templates: the kinds of lines with their counts
and line ranges, a slot's few values counted - `{hit@<n>=<n> x39 | skipped x1}` -, phases, and what
happened once or twice: RARE). The model gets the digest - structure, first / last lines, errors, and at
the bottom PYTHON FACTS and `now:` (the date and time) - and the question; it may ask for more with one
line - GREP <regex> | TAIL <n> | LINES <a>-<b> | TEMPLATE T<n> - which Python runs (<= 3 times, `--steps N`).
The person sees both: the model's answer and the PYTHON FACTS it was given (a question Python cannot
answer still gets the model's reading). Sizes follow the model's context (num_ctx, or `--ctx N`): the
digest ~40 %, the requests ~35 %; `--tail N` sets the last lines shown. So a 4k model keeps any log.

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
SYSTEM = ("You keep watch over a long-running process for a person. You see a digest of its log: its structure "
          "(templates: the kinds of lines, how often, where), the first and last lines, the error lines, and at the "
          "bottom PYTHON FACTS - measured by a program, exact: trust them over your own reading of the lines. "
          "'now' is the current date and time. Answer the question from what you see, and quote the log lines "
          "(with their numbers) or the facts your answer rests on - never a bare yes or no. A line marked STALLED, "
          "ERRORS or RARE matters. If a note says what the run should do, check the log against it. Say plainly "
          "when the log does not show something. If you need more of the log, reply with ONE line only: "
          "GREP <regex>  or  TAIL <n>  or  LINES <a>-<b>  or  TEMPLATE T<n>.")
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


# ── the structure: templates (Drain-lite) ────────────────────────────────────
# A log line -> its template: quoted strings, hex, N/M, paths and numbers masked; lines with as many tokens and
# the same first token join a template when >= SIM of their tokens agree (a differing token becomes a slot,
# <*>). For a slot with few distinct values the values are counted: "hit@<n>=<n> x39 | skipped x1" - a rare
# value, like a rare template, is where a run went its own way. Drain: He et al., ICWS 2017; Loghub: Zhu et
# al., ICSE-SEIP 2019. Mined incrementally: .1bcoder/keep/<name>/templates.json keeps what was read.

MASKS = [(re.compile(r"'[^'\n]*'|\"[^\"\n]*\""), "<s>"),
         (re.compile(r"\b0x[0-9a-fA-F]+\b|\b[0-9a-f]{8,}\b"), "<h>"),
         (re.compile(r"\d+\s*/\s*\d+"), "<n>/<n>"),
         (re.compile(r"[\w.:~-]*[/\\][\w./\\:~-]+"), "<p>"),
         (re.compile(r"\d+(?:\.\d+)?"), "<n>")]
SIM = 0.6
MAX_GROUPS = 400
MAX_VALUES = 6          # a slot with more distinct values is just <*>
TPL_VERSION = 1


def _mask(line):
    for rx, rep in MASKS:
        line = rx.sub(rep, line)
    return line.split()


def _mine(state, lines, first_no):
    """Add lines (numbered from first_no) to the templates of state, in place."""
    groups, index = state["groups"], state.setdefault("index", {})
    for k, line in enumerate(lines):
        n = first_no + k
        toks = _mask(line)
        if not toks:
            continue
        key = f"{len(toks)}|{toks[0]}"
        best = None
        for gi in index.get(key, []):
            g = groups[gi]
            agree = sum(1 for a, b in zip(g["t"], toks) if a == b or a == "<*>")
            if agree / len(toks) >= SIM:
                best = g
                break
        new = best is None
        if new:
            if len(groups) >= MAX_GROUPS:
                state["other"] = state.get("other", 0) + 1
                continue
            best = {"id": len(groups), "t": toks, "n": 0, "a": n, "b": n, "v": {}}
            groups.append(best)
            index.setdefault(key, []).append(best["id"])
        else:
            for i, (a, b) in enumerate(zip(best["t"], toks)):
                if a != "<*>" and a != b:                       # a token becomes a slot: its values so far
                    best["v"][str(i)] = {a: [best["n"], best["a"]]}
                    best["t"][i] = "<*>"
            for i, vals in best["v"].items():
                if vals is None:
                    continue
                v = toks[int(i)]
                if v in vals:
                    vals[v][0] += 1
                elif len(vals) >= MAX_VALUES:
                    best["v"][i] = None
                else:
                    vals[v] = [1, n]
        best["n"] += 1
        best["b"] = n
        ph = state["phases"]                                    # a phase starts where new templates start
        if new and not state.get("prev_new") and ph:
            ph.append({"a": n, "b": n, "c": {}})
        elif not ph:
            ph.append({"a": n, "b": n, "c": {}})
        ph[-1]["b"] = n
        ph[-1]["c"][str(best["id"])] = ph[-1]["c"].get(str(best["id"]), 0) + 1
        state["prev_new"] = new
    return state


def templates(j, lines, final=False):
    """The job's templates, mined incrementally; the last line only when the job is over (a bar may grow)."""
    path = os.path.join(_dir(j["name"]), "templates.json")
    stamp = lines[0][:200] if lines else ""
    try:
        with open(path, encoding="utf-8") as fh:
            st = json.load(fh)
        if st.get("version") != TPL_VERSION or st.get("stamp") != stamp or st["done"] > len(lines):
            raise ValueError("another log")                     # rewritten or rotated: start again
    except (OSError, ValueError, KeyError):
        st = {"version": TPL_VERSION, "stamp": stamp, "done": 0, "groups": [], "phases": [], "index": {}}
    upto = len(lines) if final else max(0, len(lines) - 1)
    if upto > st["done"]:
        _mine(st, lines[st["done"]:upto], st["done"] + 1)
        st["done"] = upto
        if os.path.isdir(_dir(j["name"])):
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(st, fh)
    return st


def _tpl_text(g, width=150):
    """A template with its few-valued slots spelled out: task <n>/<n> {hit@<n>=<n> x39 | skipped x1}."""
    out = []
    for i, t in enumerate(g["t"]):
        vals = g["v"].get(str(i)) if t == "<*>" else None
        if vals:
            out.append("{" + " | ".join(f"{v} x{c}" for v, (c, _) in
                                         sorted(vals.items(), key=lambda kv: -kv[1][0])) + "}")
        else:
            out.append(t)
    s = " ".join(out)
    return s if len(s) <= width else s[:width - 3] + "..."


def _rare(st, total):
    """[(line, text)] - templates seen once or twice, and rare values of a common template's slot."""
    out = []
    if total < 20:
        return out
    for g in st["groups"]:
        if g["n"] <= 2:
            out.append((g["a"], f"line {g['a']}: a line seen {'once' if g['n'] == 1 else 'twice'}: "
                                f"{' '.join(g['t'])[:120]}"))
        elif g["n"] >= 10:
            for i, vals in g["v"].items():
                for v, (c, first) in (vals or {}).items():
                    if c <= 2 and c * 10 <= g["n"]:
                        out.append((first, f"line {first}: value '{v}' only {c} of {g['n']} times in "
                                           f"T{g['id']} ({_tpl_text(g, 80)})"))
    return sorted(out)


def _fits(g, toks):
    """A masked line belongs to template g: as many tokens, and every token but a slot the same."""
    return len(toks) == len(g["t"]) and all(a == "<*>" or a == b for a, b in zip(g["t"], toks))


# ── the facts (Python) ───────────────────────────────────────────────────────

def _dur(s):
    s = int(max(0, s))
    if s < 90:
        return f"{s} s"
    if s < 5400:
        return f"{s // 60} min"
    return f"{s // 3600} h {s % 3600 // 60} min"


def _ago(t):
    return _dur(time.time() - t) + " ago"


def _clock(t):
    """14:32 today, else 2026-11-16 14:32."""
    lt = time.localtime(t)
    return time.strftime("%H:%M" if lt[:3] == time.localtime()[:3] else "%Y-%m-%d %H:%M", lt)


def facts(j, stall=STALL, sample=True, mine=True):
    """Everything Python can tell about a job, as a dict; and the log's lines."""
    path = _log_path(j)
    lines = _lines(path)
    state, why = _state(j)
    f = {"name": j["name"], "state": state, "why": why, "cmd": j.get("cmd", ""), "cwd": j.get("cwd", ""),
         "note": j.get("note", ""), "log": path, "lines": len(lines), "start": j.get("start"),
         "exit": j.get("exit")}
    try:
        st = os.stat(path)
        f["size"], f["quiet"], f["mtime"] = st.st_size, time.time() - st.st_mtime, st.st_mtime
    except OSError:
        f["size"], f["quiet"], f["mtime"] = 0, None, None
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
    f["tpl"] = templates(j, lines, final=state not in ("RUNNING", "UNKNOWN")) if mine else None
    f["rare"] = _rare(f["tpl"], len(lines)) if mine else []
    return f, lines


def python_facts(f, max_rare=4):
    """What Python knows for sure - for the person and, as input, for the model. The time is the last line."""
    out = ["PYTHON FACTS (measured by a program - exact):"]
    st = f["state"]
    if st == "RUNNING":
        out.append(f"  state: RUNNING - {f['why']}" + (f", started {_clock(f['start'])}" if f.get("start") else ""))
    elif st in ("FINISHED", "FAILED", "STOPPED"):
        out.append(f"  state: {st} - {f['why']} (at {_clock(f['exit']['end'])})" if f.get("exit") else
                   f"  state: {st} - {f['why']}")
    else:
        out.append(f"  state: {st} - {f['why']}")
    p = f["progress"]
    if p:
        line = f"  progress: {p[0]}/{p[1]} ({100 * p[0] // p[1]} %) at line {p[2]}"
        if f.get("eta"):
            line += f"; {f['rate']:.1f}/min, ~{_dur(f['eta'])} left (until ~{_clock(time.time() + f['eta'])})"
        out.append(line)
    else:
        out.append("  progress: no N/M mark in the last 200 lines")
    if f["quiet"] is None:
        out.append("  output: no log file yet")
    else:
        out.append(f"  output: {f['lines']} lines, last write {_clock(f['mtime'])} ({_dur(f['quiet'])} ago)")
    if f["stalled"]:
        out.append(f"  STALLED: NO OUTPUT FOR {_dur(f['quiet']).upper()} (since {_clock(f['mtime'])}) WHILE RUNNING")
    errs = f["errors"]
    if errs:
        out.append(f"  ERRORS: {len(errs)} error-like line(s), the last at line {errs[-1][0]}: {errs[-1][1].strip()[:140]}")
    else:
        out.append("  errors: none")
    rare = f.get("rare") or []
    if rare:
        out.append(f"  RARE: {len(rare)} thing(s) that happened once or twice" + (f", the last {max_rare}" if len(rare) > max_rare else "") + ":")
        out += [f"    {t}" for _, t in rare[-max_rare:]]
    if st in ("FINISHED", "FAILED", "STOPPED", "GONE") and f["lines"]:
        out.append(f"  the last line: {f['last_line'][:160]}" if f.get("last_line") else "")
    now = time.time()
    out.append(f"now: {time.strftime('%Y-%m-%d %H:%M:%S (%a)', time.localtime(now))}")
    return "\n".join(l for l in out if l)


# ── the digest: sizes from the model's context ───────────────────────────────

CHARS_PER_TOKEN = 2.0      # a log tokenizes poorly (numbers, symbols): measured ~1.8 with gemma3 / qwen3


def sizes(num_ctx, steps=STEPS, tail=None):
    """How much of the log a model of num_ctx tokens sees: the digest ~40 %, the GREP/TAIL rounds ~35 %
    together, the rest for the system prompt, the question and the answer."""
    c = max(1024, int(num_ctx or 4096))
    return {"tail": tail if tail is not None else max(4, min(40, c // 400)),
            "templates": max(5, min(40, c // 350)),
            "rare": max(3, min(15, c // 800)),
            "errors": max(2, min(12, c // 1000)),
            "digest": int(c * CHARS_PER_TOKEN * 0.40),
            "round": int(c * CHARS_PER_TOKEN * 0.35 / max(1, steps))}


def _render(f, lines, sz, head=True):
    out = [f"JOB {f['name']}",
           f"command: {f['cmd']}" if f["cmd"] else "",
           f"folder: {f['cwd']}" if f["cwd"] else "",
           f"note (what the run should do): {f['note']}" if f["note"] else "",
           f"log: {f['log']} - {f['lines']} lines, {f['size'] // 1024} KB"]
    st = f.get("tpl")
    if st and st["groups"]:
        gs = sorted(st["groups"], key=lambda g: -g["n"])[:sz["templates"]]
        out.append(f"structure: {st['done']} lines -> {len(st['groups'])} templates"
                   + (f", the {len(gs)} most frequent" if len(gs) < len(st["groups"]) else "") + ":")
        out += [f"  T{g['id']:<3} x{g['n']:<6} lines {g['a']}-{g['b']}  {_tpl_text(g)}"
                for g in sorted(gs, key=lambda g: g["a"])]
        ph = st["phases"]
        if len(ph) > 1:
            show = ph if len(ph) <= 6 else ph[:2] + [None] + ph[-3:]
            out.append(f"phases (a phase starts where new templates start): {len(ph)}")
            for p in show:
                out.append("  ..." if p is None else
                           f"  lines {p['a']}-{p['b']}: " + ", ".join(f"T{t} x{c}" for t, c in
                                                                     sorted(p["c"].items(), key=lambda kv: -kv[1])[:5]))
    if head and len(lines) > sz["tail"] + 3:
        out.append("first lines:\n" + _squeeze([(i + 1, lines[i]) for i in range(3)]))
    if sz["tail"]:
        out.append(f"last lines:\n{_tail(lines, sz['tail']) or '(empty)'}")
    errs = f["errors"]
    if errs:
        near = sorted({k for n, _ in errs[-sz["errors"]:] for k in (n - 1, n, n + 1) if 1 <= k <= len(lines)})
        out.append(f"error-like lines: {len(errs)}" + (f", the last {sz['errors']}" if len(errs) > sz["errors"] else "")
                   + ", each with the lines around it:\n" + _squeeze([(k, lines[k - 1]) for k in near]))
    out.append(python_facts(f, sz["rare"]))               # last: the facts and the time, nearest the question
    return "\n".join(l for l in out if l)


def digest(f, lines, sz=None):
    """The model's input from Python, shrunk to sz['digest'] characters: fewer last lines, then templates."""
    sz = dict(sz or sizes(4096))
    f["last_line"] = lines[-1].strip() if lines else ""
    text = _render(f, lines, sz)
    while len(text) > sz["digest"] and (sz["tail"] > 2 or sz["templates"] > 3 or sz["errors"] > 1):
        if sz["tail"] > 2:
            sz["tail"] -= 2
        elif sz["templates"] > 3:
            sz["templates"] -= 2
        else:
            sz["errors"] -= 1
        text = _render(f, lines, sz, head=False)
    if len(text) > sz["digest"]:                          # still too long: keep the bottom (facts, time)
        text = "...\n" + text[-sz["digest"]:]
    return text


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
    """GREP x / TAIL n / LINES a-b / TEMPLATE Tn on a line of its own -> (kind, arg), else None."""
    for l in reply.splitlines():
        m = re.match(r"\s*(?:ACTION:\s*)?(GREP|TAIL|LINES|TEMPLATE)\s+(.+?)\s*$", l)
        if m:
            return m.group(1), m.group(2).strip().strip("`'\"/")
    return None


def _more(kind, arg, lines, f, limit):
    if kind == "GREP":
        return _grep(lines, arg)[0]
    if kind == "TAIL":
        return _tail(lines, min(int(re.sub(r"\D", "", arg) or TAIL), 80))
    if kind == "TEMPLATE":
        m = re.search(r"\d+", arg)
        gs = (f.get("tpl") or {}).get("groups", [])
        if not m or int(m.group()) >= len(gs):
            return f"(no template {arg}; there are T0-T{len(gs) - 1})"
        g = gs[int(m.group())]
        hits = [(i + 1, l) for i, l in enumerate(lines) if _fits(g, _mask(l))]
        return f"T{g['id']}: {len(hits)} line(s), the last 20:\n" + _squeeze(hits[-20:])
    m = re.match(r"(\d+)\s*[-:]\s*(\d+)", arg)
    return _span(lines, int(m.group(1)), int(m.group(2))) if m else "(LINES needs <a>-<b>)"


def ask(chat, j, question, steps=STEPS, tail=None, num_ctx=None):
    """-> (facts, the Python facts text, the model's reply)."""
    f, lines = facts(j)
    sz = sizes(num_ctx or getattr(chat, "num_ctx", 4096), steps, tail)
    text = digest(f, lines, sz)
    pf = python_facts(f, sz["rare"])
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{text}\n\nQuestion: {question}"}]
    reply = ""
    for step in range(steps + 1):
        chat._sep("keep: the model" if step == 0 else f"keep: the model, step {step + 1}")
        reply = re.sub(r"<think>.*?</think>", "", chat._stream_chat(msgs) or "", flags=re.S).strip()
        req = _request(reply) if step < steps else None
        if not req:
            break
        kind, arg = req
        more = _more(kind, arg, lines, f, sz["round"])[: sz["round"]]
        print(f"-> {kind} {arg}\n{more}")
        msgs += [{"role": "assistant", "content": reply},
                 {"role": "user", "content": f"{kind} {arg}:\n{more}\n\nNow answer the question: {question}"
                                             + ("" if step + 1 < steps else " (no more log requests)")}]
    return f, pf, reply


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
    tail, args = _opt(args, "--tail")
    ctx, args = _opt(args, "--ctx")
    tail = int(tail) if tail else None
    ctx = int(ctx) if ctx else None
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
            print(card(facts(j, sample=False, mine=False)[0]))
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
        f, lines = facts(j)
        text = digest(f, lines, sizes(ctx or getattr(chat, "num_ctx", 4096), steps, tail))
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
        f0, _ = facts(j, stall=stall, mine=False)
        n_err, event, last = len(f0["errors"]), None, ""
        try:
            while True:
                j = _load(j["name"]) or j
                f, _ = facts(j, stall=stall, mine=False)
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

    f, pf, reply = ask(chat, j, question, steps=steps, tail=tail, num_ctx=ctx)
    chat._sep("keep: python")
    print(pf)                                              # the person sees both: what Python measured
    text = f"[keep {j['name']}] {question}\n{pf}\nthe model: {reply}"   # and what the model made of it
    return _out(chat, text)
