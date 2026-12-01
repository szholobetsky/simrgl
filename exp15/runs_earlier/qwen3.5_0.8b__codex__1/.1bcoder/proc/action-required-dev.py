"""action-required — gate that fails if agent reply has no ACTION: and no done signal.

Forces the agent to always either issue a concrete command (ACTION: /...)
or explicitly declare task completion. Prevents the agent from stalling in
a "thinking out loud" loop without taking any real action.

If a likely command is found in the text (e.g. /read, /find used mid-sentence),
the FAIL message includes a formatting hint to help the model self-correct.

A reply with a ``` code block and no ACTION: is code written but not applied
(small models stop there). The hint then names the one command that applies
it, with the file: /replace_def <file> when the block's function is already in
the file, /add_def <file> when it is new, /save_code <file> for a whole file —
whichever of them the agent has (BCODER_AGENT_TOOLS). The file comes from the
fence (```python calc.py), else from a file name in the reply or the task
(BCODER_TASK) that exists in the folder. Hints show real commands from the
agent's own tools, never a placeholder (models copy hints literally).

Recognized completion signals (case-insensitive):
  "task is done"  "task is complete"  "all done"  "done."  "finished."
  "no further action"  "nothing more to do"

Usage in agent file:
  gates =
      action-required

Usage from session:
  /proc gate on action-required

Output:
  FAIL: no ACTION: command and no completion signal [— did you mean: ACTION: /read]
  FAIL: use a line like ACTION: /read calc.py to act or write 'task is done' to finish
  FAIL: you wrote code but did not apply it — add this line under the code block: ACTION: /replace_def calc.py

Examples:
  > /proc gate on action-required
  > /agent run refactor.txt
  # → agent must issue a command or say done each turn
  # → pure commentary is rejected and the step retried

  Pair with pattern-gate for stricter agents:
    gates =
        action-required
        pattern-gate "I need to" "no planning — act or say done"
        pattern-gate "I would"   "no conditional thoughts — act or say done"
"""
import os, re, sys

DONE_PHRASES = [
    "task is done", "task is complete", "task complete",
    "all done", "done.", "complete.", "finished.",
    "no further action", "nothing more to do",
    "done:",            # --done / --preplan: "DONE: <conclusion>" closes a plan step
]

KNOWN_CMDS = [
    "replace_def", "add_def", "save_code",
    "read", "readln", "find", "edit", "insert", "save", "patch", "fix",
    "run", "tree", "map", "agent", "ask", "script", "diff", "ctx",
]

reply = sys.stdin.read()
tools = [t.strip() for t in os.environ.get("BCODER_AGENT_TOOLS", "").split(",") if t.strip()]
task = os.environ.get("BCODER_TASK", "")
workdir = os.environ.get("BCODER_WORKDIR", ".")

# at a line start, or after a list number / bullet ("1. ACTION: /tree") — the agent loop
# takes those too, so the gate must not reject a reply the loop would act on
has_action = bool(re.search(r'^\s*(?:\d+[.)]|[-*])?\s*ACTION:\s*/', reply, re.MULTILINE))
has_done   = any(p in reply.lower() for p in DONE_PHRASES)


def has(tool):
    return not tools or tool in tools


def target_file(info):
    """The file the code is for: the fence's file name, else a file name in the
    reply or the task that exists in the folder."""
    m = re.search(r'([\w./\\-]+\.[A-Za-z0-9]{1,8})\s*$', info.strip())
    if m:
        return m.group(1)
    file_re = r'[\w./\\-]+\.[A-Za-z][A-Za-z0-9]{0,7}\b'
    m = re.search(file_re, task)                # the task names it ("create expr.py", "fix calc.py")
    if m:
        return m.group(0)
    for name in re.findall(file_re, reply):
        if os.path.isfile(os.path.join(workdir, name)):
            return name
    return None


def code_hint():
    m = re.search(r'```([^\n]*)\n(.*?)```', reply, re.DOTALL)
    if not m:
        return ""
    info, code = m.group(1), m.group(2)
    path = target_file(info)
    if not path:
        return ""
    text = ""
    try:
        with open(os.path.join(workdir, path), encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        pass
    names = re.findall(r'^\s*(?:async\s+)?(?:def|class|function|func|fn|fun|sub|procedure)\s+(\w+)',
                       code, re.MULTILINE | re.IGNORECASE)
    try:                                        # the same finder /replace_def uses, when it is importable
        import def_span
        ext = os.path.splitext(path)[1].lower()
        names = [n for _i, n in def_span.definitions(code.splitlines(), ext)] or names
        have = {n for _i, n in def_span.definitions(text.splitlines(), ext)}
    except Exception:
        have = set(re.findall(r'^\s*(?:async\s+)?(?:def|class|function|func|fn|fun|sub|procedure)\s+(\w+)',
                              text, re.MULTILINE | re.IGNORECASE))
    whole = not text or (len(names) > 1 and set(names) >= have and have)
    if whole and has("save_code"):
        cmd = f"/save_code {path}"
    elif names and names[0] in have and has("replace_def"):
        cmd = f"/replace_def {path}"
    elif names and has("add_def"):
        cmd = f"/add_def {path}"
    elif has("save_code"):
        cmd = f"/save_code {path}"
    else:
        return ""
    return f"you wrote code but did not apply it — add this line under the code block: ACTION: {cmd}"


def example():
    """A real command for the hint: the agent's first tool, with a file when one is known."""
    tool = next((t for t in tools if " " not in t), "read") if tools else "read"
    path = target_file("") if tool in ("read", "readln") else None
    return f"ACTION: /{tool} {path}" if path else f"ACTION: /{tool}"


if not has_action and not has_done:
    # look for a likely command at the START of a line (intentional invocation)
    # ignore mentions mid-sentence like "they use /read to..."
    suggestion = ""
    for cmd in KNOWN_CMDS:
        if has(cmd) and re.search(rf'(?<![A-Za-z])/{cmd}\b', reply):
            suggestion = f" — did you mean: ACTION: /{cmd}"
            break

    print(f"FAIL: no ACTION: command and no completion signal{suggestion}")
    hint = code_hint()
    if hint:
        print(f"FAIL: {hint}")
    else:
        print(f"FAIL: use a line like {example()} to act or write 'task is done' to finish")
