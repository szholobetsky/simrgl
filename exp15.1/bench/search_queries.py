"""Which query gives /search_code the files a new sqlfluff rule needs?

    python search_queries.py

The same triangulation the agent's /search_code runs (simargl triangulate), on the
sqlfluff copy, for: the whole agent task, its first sentence (the "what", no
instructions to the agent), and a small model's rewrite as an issue title. Printed:
where the files a rule needs land in the top 20.
"""
import os
import subprocess

WS = os.environ.get("SQLFLUFF_WS", os.path.join(os.environ.get("TEMP", "."), "claude",
                                                "C--Projects-simrgl", "c04cd08c-c41d-4a95-aa4c-9156265e40bf",
                                                "scratchpad", "sqlfluff_base"))
NEEDED = {
    "src/sqlfluff/rules/aliasing/AL06.py": "near rule (alias length)",
    "src/sqlfluff/rules/aliasing/__init__.py": "registration of a group",
    "src/sqlfluff/core/default_config.cfg": "config default",
    "src/sqlfluff/core/rules/config_info.py": "config description",
    "src/sqlfluff/core/rules/base.py": "BaseRule",
    "src/sqlfluff/rules/references/RF05.py": "near rule (identifiers)",
}
QUERIES = {
    "whole task": ("add a new lint rule to sqlfluff that reports identifiers (column, table and function names) "
                   "longer than 8 characters. Find how the existing rules are written and registered, write the "
                   "new rule the same way, and check it with python -m sqlfluff lint on a small SQL file."),
    "first sentence": ("add a new lint rule to sqlfluff that reports identifiers (column, table and function names) "
                       "longer than 8 characters"),
    "granite4.1:3b title": "Add lint rule for long identifiers in SQLFluff",
    "short, no project name": "add a new lint rule that reports identifiers longer than 8 characters",
    "code words": "rule max identifier length config alias length",
    # "identifier" read as "ID" by gpt-oss (it grepped "ID"): the same task with "names"
    "names": "add a new lint rule that reports table and column names longer than 8 characters",
    "names of objects": "add a new lint rule that reports names of tables, columns and functions longer than 8 characters",
}

# Magura (concepts/MAGURA.md §14): the task's glossary terms -> their images in the code
GLOSSARY = r"C:\Projects\simrgl\exp14.1\.1bcoder\glossary\sqlfluff-docs"


def paths_of(cmd):
    p = subprocess.run(cmd, cwd=WS, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return [l.strip() for l in p.stdout.splitlines() if l.strip() and not l.startswith(("(", "note"))]


def show(label, paths):
    print(f"   -- {label}")
    for f, why in NEEDED.items():
        rank = paths.index(f) + 1 if f in paths else None
        print(f"   {('#' + str(rank)) if rank else '—':>4}  {why:26} {f}")


if __name__ == "__main__":
    for name, q in QUERIES.items():
        tri = paths_of(["simargl", "triangulate", q, "--top-n", "20", "--format", "paths"])
        mag = paths_of(["magura", "search", q, "--glossary", GLOSSARY, "--top", "20", "--format", "paths"])
        print(f"== {name}: {q[:70]}{'…' if len(q) > 70 else ''}")
        show("triangulate", tri)
        show("magura", mag)
        union = set(tri[:10]) | set(mag[:10])
        print(f"   needed files in the top 10: triangulate {sum(f in tri[:10] for f in NEEDED)}, "
              f"magura {sum(f in mag[:10] for f in NEEDED)}, both lists together {sum(f in union for f in NEEDED)} "
              f"of {len(NEEDED)} ({len(union)} files to look at)\n")
