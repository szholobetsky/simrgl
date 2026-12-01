"""exp20 — the same D-masks expansion as boyan.masks.expand, vectorized (numpy) for speed.

boyan's expand asks gensim's predict_output_word for the whole vocabulary once per context and
builds a Python list of ~10^5 pairs each time (~10 s a query). Here the same sum of probabilities
(CBOW mean of the context's input vectors · syn1neg, softmax over the vocabulary, as gensim does)
is one matrix product. Nothing in boyan is changed: `patch()` swaps the function for this process.
Checked against the original on real queries (`python fastmasks.py sonar`).
"""
from __future__ import annotations

import numpy as np

from boyan import masks
from boyan.text import STOP, words

_orig = masks.expand


def expand(model, query, vocab, top=masks.TOP, head=masks.HEAD):
    text = " ".join(words(query)[:head])
    k2i = model.wv.key_to_index
    qw = [w for w in words(text) if w in k2i]
    if not qw:
        return []
    contexts = [qw] if len(qw) == 1 else [qw[:i] + qw[i + 1:] for i in range(len(qw))]
    V = model.wv.vectors
    H = np.stack([V[[k2i[w] for w in c]].sum(axis=0) / (len(c) if model.cbow_mean else 1)
                  for c in contexts])
    P = np.exp(H @ model.syn1neg.T)
    P /= P.sum(axis=1, keepdims=True)
    score = P.sum(axis=0)
    out, seen = [], set(qw)
    keys = model.wv.index_to_key
    for i in np.argsort(-score, kind="stable"):
        w = keys[i]
        if w in seen or (vocab and w not in vocab) or w in STOP:
            continue
        seen.add(w)
        out.append(w)
        if len(out) == top:
            break
    return out


def patch():
    masks.expand = expand


if __name__ == "__main__":
    import os
    import sys
    import time
    from boyan import search as bsearch
    from common import wdir, tests
    p = sys.argv[1]
    ix = bsearch.Index(os.path.join(wdir(p), "boyan"))
    same = 0
    for t in tests(p)[:8]:
        q = t["title"] + "\n" + t["desc"]
        t0 = time.time(); a = ix.expand(q); t1 = time.time()
        patch(); b = ix.expand(q); t2 = time.time(); masks.expand = _orig
        same += a == b
        print(f"{t['task']} orig {t1 - t0:.1f}s fast {t2 - t1:.2f}s same {a == b}", "" if a == b else (a, b))
    print("identical", same, "of 8")
