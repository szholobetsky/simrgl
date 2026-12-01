"""exp20 — a plain code search: BM25 over the files of the code at the cut. No svitovyd, no model.

Why: boyan's D-masks words are chosen from the code's own words (`code_words`); they translate
toward the language of the code, not of the tracker. exp16.5 showed the gain where the words meet
the code (svitovyd 44 → 57 gold files, p = 0.008) and hardly any where they meet past tasks
(simargl). exp20's first retrievers read past tasks only; this one reads the code.

A file's document = the words of its path + the identifier-split, stemmed words of its text
(common.words, the same tokens as the queries). Tracked files only, no dot paths, no binary files
(a NUL byte in the first 8 KB), at most MAX_BYTES read. BM25 k1 1.2, b 0.75; the query terms carry
weights (base 1, added W) as in evaluate2. Cached: Data/exp20/<p>/code_bm25.npz + .json.

python code_index.py sonar|flink    (builds the cache and prints a test query)
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from collections import Counter

import numpy as np
from scipy import sparse

from common import wdir, words
from bm25 import hidden, _STOP

K1, B = 1.2, 0.75
MAX_BYTES = 300_000


def _terms(text):
    return [x for x in words(text) if x not in _STOP and len(x) > 1]


class Code:
    def __init__(self, project: str):
        w = wdir(project)
        cache = os.path.join(w, "code_bm25")
        if os.path.exists(cache + ".npz"):
            self.M = sparse.load_npz(cache + ".npz").tocsc()
            meta = json.load(open(cache + ".json", encoding="utf-8"))
            self.files, self.vocab = meta["files"], {t: i for i, t in enumerate(meta["vocab"])}
            return
        t0 = time.time()
        repo = os.path.join(w, "repo")
        paths = subprocess.run(["git", "-C", repo, "ls-files"], capture_output=True, text=True,
                               encoding="utf-8").stdout.splitlines()
        files, vocab, rows, cols, vals, dl = [], {}, [], [], [], []
        for p in paths:
            if hidden(p):
                continue
            try:
                with open(os.path.join(repo, p), "rb") as f:
                    raw = f.read(MAX_BYTES)
            except OSError:
                continue
            if b"\0" in raw[:8192]:
                continue
            c = Counter(_terms(p.replace("/", " ").replace(".", " ") + " " + raw.decode("utf-8", "replace")))
            if not c:
                continue
            i = len(files)
            files.append(p)
            dl.append(sum(c.values()))
            for t, n in c.items():
                j = vocab.setdefault(t, len(vocab))
                rows.append(i); cols.append(j); vals.append(n)
        tf = sparse.csr_matrix((np.array(vals, np.float32), (rows, cols)), shape=(len(files), len(vocab)))
        N = len(files)
        df = np.bincount(np.array(cols), minlength=len(vocab))
        idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.array(dl, np.float32)
        norm = K1 * (1 - B + B * dl / dl.mean())
        tf = tf.tocoo()
        v = tf.data * (K1 + 1) / (tf.data + norm[tf.row]) * idf[tf.col]
        self.M = sparse.csr_matrix((v.astype(np.float32), (tf.row, tf.col)), shape=tf.shape).tocsc()
        self.files, self.vocab = files, vocab
        sparse.save_npz(cache + ".npz", self.M.tocsr())
        inv = sorted(vocab, key=vocab.get)
        json.dump({"files": files, "vocab": inv}, open(cache + ".json", "w", encoding="utf-8"))
        print(f"{project} code index: {N} files, {len(vocab)} terms, {self.M.nnz} cells, "
              f"{time.time() - t0:.0f} s", flush=True)

    def rank(self, base: str, added=(), w: float = 0.0, n: int = 100):
        weights = {t: 1.0 for t in set(_terms(base))}
        for t in set(_terms(" ".join(added))):
            weights.setdefault(t, w)
        idx = [(self.vocab[t], x) for t, x in weights.items() if t in self.vocab and x > 0]
        if not idx:
            return []
        q = sparse.csc_matrix((np.array([x for _, x in idx], np.float32),
                               ([j for j, _ in idx], [0] * len(idx))), shape=(self.M.shape[1], 1))
        s = (self.M @ q).toarray().ravel()
        top = np.argpartition(-s, min(n, len(s) - 1))[:n]
        top = top[np.argsort(-s[top])]
        return [self.files[i] for i in top if s[i] > 0]


if __name__ == "__main__":
    c = Code(sys.argv[1])
    print(c.rank("quality gate condition on new code")[:5])
