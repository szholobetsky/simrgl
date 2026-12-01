"""exp16.2 — simargl alone on the 14 plain-language tasks: past tasks as the parrot's training set
(the task text -> the nearest past tasks -> their files), and an embedding of the code files.
The rank of the gold rule file among the files simargl returns. Run in the sqlfluff clone."""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from translator import TASKS  # noqa: E402

GROUP = {"AL": "aliasing", "AM": "ambiguous", "CP": "capitalisation", "CV": "convention",
         "LT": "layout", "RF": "references", "ST": "structure"}
INDEXES = [("sqlfluff", "past tasks, granite-embedding:30m", "task"),
           ("sqlfluff-simargl", "past tasks, bge-large", "task"),
           ("sqlfluff-simargl-code", "code files, granite-embedding:30m", "file")]


def old_codes():
    """A rule's code before sqlfluff 2.0 (aliases = ("L066",)): the task history knows the old paths."""
    import glob, re
    out = {}
    for f in glob.glob("src/sqlfluff/rules/*/[A-Z][A-Z][0-9][0-9].py"):
        m = re.search(r'aliases\s*=\s*\(([^)]*)\)', open(f, encoding="utf-8").read())
        out[os.path.basename(f)[:-3]] = re.findall(r'"(L\d{3})"', m.group(1)) if m else []
    return out


OLD = old_codes()


def files(project, q, mode, top=50):
    r = subprocess.run(["simargl", "search", q, "--mode", mode, "--format", "json", "--project", project,
                        "--top-n", str(top), "--top-k", str(top * 4)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    try:
        return [f["path"].replace("\\", "/") for f in json.loads(r.stdout).get("files", [])]
    except ValueError:
        return []


out = [f"{'gold':6} " + " ".join(f"{p[:20]:>21}" for p, _, _ in INDEXES) + "   task"]
top5 = {p: 0 for p, _, _ in INDEXES}
t0 = time.time()
for q, gold in TASKS:
    want = [f"src/sqlfluff/rules/{GROUP[gold[:2]]}/{gold}.py"] + [f"src/sqlfluff/rules/{o}.py" for o in OLD.get(gold, [])]
    cells = []
    for p, _, mode in INDEXES:
        got = files(p, q, mode)
        pos = next((i + 1 for i, f in enumerate(got) if any(f.endswith(w) for w in want)), None)
        top5[p] += bool(pos and pos <= 5)
        cells.append(f"#{pos}" if pos else "-")
    out.append(f"{gold:6} " + " ".join(f"{c:>21}" for c in cells) + f"   {q}")
out += ["", f"gold rule file in the top 5, of {len(TASKS)}: {top5}",
        "indexes: " + "; ".join(f"{p} = {d} (--mode {m})" for p, d, m in INDEXES),
        "gold: the rule file today or its pre-2.0 path (rules/L0nn.py, from the rule's aliases)",
        f"time: {time.time() - t0:.0f} s"]
text = "\n".join(out)
print(text)
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "simargl_alone.txt"), "w", encoding="utf-8").write(text + "\n")
