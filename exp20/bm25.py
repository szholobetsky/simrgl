"""exp20 — past tasks (the cut's db), BM25 over them, RM3-style feedback terms, BugLocator-style
file scores.

Past(project): tasks = {name: (text, first date)}, files = {name: set(paths)}, tree = the cut's files.
  rank(query, n)        -> [(task, score)] by BM25 (k1 1.2, b 0.75) over identifier-split, stemmed words
  rank_files(query)     -> files ranked by sum over the top 50 tasks of score / |files of the task|
                           (BugLocator's similar-report score), only files in the cut's tree
  rm3_terms(query, k)   -> k words from the top 10 tasks: sum over them of P(w|task) x the task's
                           normalized score (relevance model RM1, the expansion terms of RM3), the
                           query's own words and stop words left out
"""
from __future__ import annotations

import math
import os
import sqlite3
import subprocess
from collections import Counter, defaultdict

from common import wdir, words, clean, parse_date
from boyan.text import STOP

K1, B = 1.2, 0.75
_STOP = set(STOP)


def hidden(path: str) -> bool:
    return any(p.startswith(".") and p not in (".", "..") for p in path.split("/"))


def module(path: str) -> str:
    """exp3's module: the first segment of the path."""
    parts = path.split("/")
    return parts[0] if len(parts) > 1 else "root"


class Past:
    def __init__(self, project: str):
        w = wdir(project)
        db = sqlite3.connect(os.path.join(w, "past.db"))
        self.files: dict[str, set] = defaultdict(set)
        first = {}
        for path, task, date in db.execute("SELECT PATH, TASK_NAME, CMT_DATE FROM COMMITS "
                                           "WHERE TASK_NAME IS NOT NULL"):
            if path and not hidden(path):
                self.files[task].add(path)
            d = parse_date(date)
            if task not in first or d < first[task]:
                first[task] = d
        self.text = {}
        for name, title, desc in db.execute("SELECT NAME, TITLE, DESCRIPTION FROM TASKS"):
            if name in self.files:
                self.text[name] = ((title or "") + "\n" + clean(desc)[:4000]).strip()
        self.order = sorted(self.text, key=lambda t: first.get(t))      # oldest first
        self.tree = set(subprocess.run(["git", "-C", os.path.join(w, "repo"), "ls-files"],
                                       capture_output=True, text=True, encoding="utf-8").stdout.splitlines())
        self._build()

    def _terms(self, text):
        return [x for x in words(text) if x not in _STOP and len(x) > 1]

    def _build(self):
        self.tf = {}
        df = Counter()
        for t in self.order:
            c = Counter(self._terms(self.text[t]))
            self.tf[t] = c
            df.update(c.keys())
        self.N = len(self.tf)
        self.df = df
        self.avgdl = sum(sum(c.values()) for c in self.tf.values()) / max(1, self.N)
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.post = defaultdict(list)
        for t, c in self.tf.items():
            for w, n in c.items():
                self.post[w].append((t, n))
        self.dl = {t: sum(c.values()) for t, c in self.tf.items()}

    def rank(self, query: str, n: int = 100):
        s = Counter()
        for w in set(self._terms(query)):
            idf = self.idf.get(w)
            if not idf:
                continue
            for t, f in self.post[w]:
                s[t] += idf * f * (K1 + 1) / (f + K1 * (1 - B + B * self.dl[t] / self.avgdl))
        return s.most_common(n)

    def rank_files(self, query: str, top_tasks: int = 50, n: int = 100):
        fs, ms = Counter(), Counter()
        for t, sc in self.rank(query, top_tasks):
            files = self.files[t]
            for f in files:
                fs[f] += sc / len(files)
            for m in {module(f) for f in files}:
                ms[m] += sc / len(files)
        files = [f for f, _ in fs.most_common() if f in self.tree][:n]
        return files, [m for m, _ in ms.most_common(n)]

    def rm3_terms(self, query: str, k: int, fb: int = 10):
        top = self.rank(query, fb)
        if not top or k <= 0:
            return []
        z = sum(s for _, s in top)
        own = set(self._terms(query))
        score = Counter()
        for t, s in top:
            c = self.tf[t]
            n = sum(c.values())
            for w, f in c.items():
                if w in own or len(w) < 3:
                    continue
                score[w] += (f / n) * (s / z)
        return [w for w, _ in score.most_common(k)]
