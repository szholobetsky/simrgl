"""exp20 — semantic fingerprints (the method of exp2 / exp3, standalone: numpy + this machine's Ollama).

A target's fingerprint = the mean of the (normalized) embeddings of the past tasks that changed it
(exp3: aggregation has no effect, avg). Targets: files (window all, exp3's best for files) and
modules = the first path segment (window: the last 1000 past tasks, exp3's w1000). A query is
ranked by cosine. Files are kept only when they are in the cut's tree.

Embeddings of the past tasks are cached in <WORK>/<p>/emb_<model>.npy (+ .json with the order).
"""
from __future__ import annotations

import json
import os
import time
import urllib.request

import numpy as np

from common import wdir
from bm25 import module

HOST = "http://127.0.0.1:11434"
MODELS = {"bge-large": "bge-large:latest", "granite": "granite-embedding:30m"}
EMB_CHARS = 2000


def embed(model: str, texts: list[str], batch: int = 16) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        chunk = [t[:EMB_CHARS] or "empty" for t in texts[i:i + batch]]
        body = json.dumps({"model": model, "input": chunk, "truncate": True}).encode()
        for attempt in range(5):
            try:
                r = json.load(urllib.request.urlopen(urllib.request.Request(
                    HOST + "/api/embed", body, {"Content-Type": "application/json"}), timeout=600))
                break
            except Exception as e:
                print("embed error", e, flush=True)
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError("Ollama does not embed")
        out += r["embeddings"]
    v = np.asarray(out, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


class Fingerprints:
    def __init__(self, past, project: str, key: str):
        self.model = MODELS[key]
        w = wdir(project)
        cache = os.path.join(w, f"emb_{key}.npy")
        order = past.order
        if os.path.exists(cache) and json.load(open(cache[:-4] + ".json")) == order:
            V = np.load(cache)
        else:
            t = time.time()
            V = embed(self.model, [past.text[x] for x in order])
            np.save(cache, V)
            json.dump(order, open(cache[:-4] + ".json", "w"))
            print(f"embedded {len(order)} past tasks with {key} in {time.time() - t:.0f} s", flush=True)
        idx = {t: i for i, t in enumerate(order)}
        self.file_names, self.file_vecs = self._agg(past, V, idx, order, lambda f: [f], tree=past.tree)
        self.mod_names, self.mod_vecs = self._agg(past, V, idx, order[-1000:], lambda f: [module(f)])

    @staticmethod
    def _agg(past, V, idx, tasks, target, tree=None):
        acc = {}
        for t in tasks:
            for f in past.files[t]:
                for x in target(f):
                    if tree is not None and x not in tree:
                        continue
                    acc.setdefault(x, []).append(idx[t])
        names = sorted(acc)
        M = np.stack([V[acc[n]].mean(axis=0) for n in names])
        M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
        return names, M

    def rank(self, qvecs: np.ndarray, n: int = 100):
        """qvecs: (q, d) normalized -> [(files, modules)] per query."""
        out = []
        F = qvecs @ self.file_vecs.T
        Mo = qvecs @ self.mod_vecs.T
        for i in range(len(qvecs)):
            fi = np.argsort(-F[i])[:n]
            mi = np.argsort(-Mo[i])[:n]
            out.append(([self.file_names[j] for j in fi], [self.mod_names[j] for j in mi]))
        return out
