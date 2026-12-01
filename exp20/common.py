"""exp20 — shared helpers: paths, the test set, the text of a task, tokens."""
from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = r"C:\Projects\Data"
WORK = os.path.join(DATA, "exp20")          # big artifacts: worktrees, past dbs, indexes

PROJECTS = {
    "sonar": {"db": os.path.join(DATA, "sonar.db"), "repo": os.path.join(DATA, "sonarqube")},
    "flink": {"db": os.path.join(DATA, "flink.db"), "repo": os.path.join(DATA, "flink")},
    # 2026-11-30: a copy of the mokosh db of the clone below (read only); `mokosh clean` run on the copy,
    # DESCRIPTION / COMMENTS replaced by their clean versions (GitHub templates, bots), tables renamed
    # TASK -> TASKS, COMMIT -> COMMITS so every exp20 script reads it as sonar / flink
    "sqlfluff": {"db": os.path.join(DATA, "sqlfluff.db"),
                 "repo": r"C:\Projects\DAnotation\Ummon\STA-2\sqlfluff"},
}
N_TEST = 200
DESC_CHARS = 800      # O and G see the same part of the description


def pdir(project: str) -> str:
    d = os.path.join(HERE, project)
    os.makedirs(d, exist_ok=True)
    return d


def wdir(project: str) -> str:
    d = os.path.join(WORK, project)
    os.makedirs(d, exist_ok=True)
    return d


def parse_date(s: str) -> datetime:
    return datetime.fromisoformat(s).astimezone(timezone.utc)


_MARKUP = [
    (re.compile(r"\{(code|noformat)[^}]*\}.*?\{\1\}", re.S), " "),   # Jira code blocks
    (re.compile(r"```.*?```", re.S), " "),
    (re.compile(r"\{(color|quote|panel)[^}]*\}"), " "),
    (re.compile(r"!\S+?\.(png|jpg|jpeg|gif)(\|[^!]*)?!", re.I), " "),  # images
    (re.compile(r"\[([^|\]]*)\|[^\]]*\]"), r"\1"),                    # [text|link] -> text
    (re.compile(r"https?://\S+"), " "),
    (re.compile(r"\[~[^\]]*\]"), " "),                                # [~user]
    (re.compile(r"(^|\n)\s*h[1-6]\.\s*"), r"\1"),
    (re.compile(r"[*_]{1,2}(\S[^*\n]*?)[*_]{1,2}"), r"\1"),
]


def clean(text: str | None) -> str:
    t = text or ""
    for rx, rep in _MARKUP:
        t = rx.sub(rep, t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    return t.strip()


def desc_part(desc: str | None) -> str:
    d = clean(desc)
    if len(d) <= DESC_CHARS:
        return d
    cut = d[:DESC_CHARS]
    sp = cut.rfind(" ")
    return cut[: sp if sp > DESC_CHARS * 0.7 else DESC_CHARS]


def read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def append_jsonl(path: str, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def tests(project: str) -> list[dict]:
    return read_jsonl(os.path.join(pdir(project), "tests.jsonl"))


# ---------------------------------------------------------------- tokens
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def split_ident(w: str) -> list[str]:
    out = []
    for part in w.split("_"):
        out += [p.lower() for p in _CAMEL.findall(part)]
    return [p for p in out if len(p) > 1 and not p.isdigit()]


def stem(w: str) -> str:
    """One crude stem (alias / aliases / aliasing), the same for every set compared."""
    for suf in ("ings", "ing", "ies", "ied", "es", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            if suf in ("ies", "ied"):
                w += "y"
            break
    return w


def words(text: str) -> list[str]:
    """Identifier-split, lower-cased, stemmed tokens."""
    out = []
    for w in _WORD.findall(text or ""):
        out += [stem(p) for p in split_ident(w)]
    return out


def code_shaped(text: str) -> list[str]:
    """Tokens that look like code: CamelCase inside, '_', a dotted name, an issue key, a path."""
    out = []
    for w in re.findall(r"\S+", text or ""):
        w = w.strip(".,;:()[]{}\"'`<>")
        if not w:
            continue
        if (re.search(r"[a-z][A-Z]", w) or "_" in w or re.fullmatch(r"[A-Z]+-\d+", w)
                or re.search(r"\w\.\w+\.\w", w) or re.search(r"\w/\w+/\w", w)
                or re.search(r"\.(java|ts|tsx|js|py|xml|yml|yaml|json|properties|scala|sql)\b", w)):
            out.append(w)
    return out
