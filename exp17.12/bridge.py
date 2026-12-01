"""exp17.12 step 1 — a bridge from everyday words: granite vs BM25 vs the D-masks model.

exp17.11 (paraphrase_loss): a newcomer's paraphrase loses 82 % of the developers' words that point to the
gold files; boyan's D-masks words and names bring back 5 %. The D-masks model (word2vec on the project only)
knows the newcomer's words in the project's sense (flavour -> pathlib) — there is no bridge from everyday
English in the project's texts. granite-embedding (a general model, already used by simargl) may have one.

What is appended to the query, and which lost pointers it brings back:
  D       boyan's 10 D-masks words (exp17.9, as magura uses them)
  N       boyan's 3 names from the neighbour tasks (exp17.9 bm25 neighbours)
  BD-k    the k names whose description is nearest by BM25 (word overlap — the control)
  GD-k    the k names whose description is nearest by granite (cosine)
  GW-10   the 10 words of the code (code_words.txt) nearest by granite, each word embedded alone
A name's description = the name + the commonest path words of its files + the titles of the past tasks it
explains best (vocabulary.json). Also: the gold files inside the chosen names' files (for N, BD, GD).
100 future tasks x two kinds of paraphrase (Claude's newcomer, qwen's); exp16.5's cut, the past only.

Run:  python bridge.py      (Ollama with granite-embedding:30m on localhost; ~10 min, mostly GW)
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
import time
from collections import Counter

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [r"C:\Projects\boyan", r"C:\Projects\simargl"]
from boyan import corpus                             # noqa: E402
from boyan.text import parts, path_words, words      # noqa: E402
from simargl.embedder import get_embedder           # noqa: E402

TMP = os.environ.get("TEMP", "/tmp")
WT = os.path.join(TMP, "exp16_plan", "cut", "sqlfluff")
IDX = os.path.join(WT, ".boyan", "past")
DB = os.path.join(TMP, "exp16_plan", "units.db")
E165 = os.path.join(HERE, "..", "exp16.5")
E179 = os.path.join(HERE, "..", "exp17.9", "tasks.jsonl")
SETS = [("Claude's paraphrases", "tasks_paraphrased.jsonl"), ("qwen's paraphrases", "tasks_qwen.jsonl")]
MODEL = "ollama://granite-embedding:30m"
PATH_WORDS = 12


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def describe(n):
    pw = Counter(w for f in n["files"] for w in set(path_words(f)))
    titles = [e["title"] for e in n.get("examples", [])]
    return f"{n['name']}: " + " ".join(w for w, _ in pw.most_common(PATH_WORDS)) + ". " + ". ".join(titles)


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.docs = [Counter(words(d)) for d in docs]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(w for d in self.docs for w in d)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, q):
        qs = set(words(q))
        out = []
        for d, L in zip(self.docs, self.len):
            s = 0.0
            for w in qs:
                f = d.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out.append(s)
        return np.array(out)


def unit(m):
    return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)


def main():
    t0 = time.time()
    v = json.load(open(os.path.join(IDX, "vocabulary.json"), encoding="utf-8"))
    names = v["names"]
    nfiles = {n["name"]: set(n["files"]) for n in names}
    desc = [describe(n) for n in names]
    code_words = [w for w in open(os.path.join(IDX, "code_words.txt"), encoding="utf-8").read().split() if len(w) >= 3]
    emb = get_embedder(MODEL)
    log(f"{len(names)} names, {len(code_words)} code words; embedding the descriptions")
    D = unit(emb.encode(desc))
    log("embedding the code words (each alone)")
    Wv = unit(emb.encode(code_words))
    bm = BM25(desc)
    defines, _ = corpus.read_map(os.path.join(WT, ".svitovyd", "map.txt"))
    db = sqlite3.connect(DB)
    dev = {}
    for r in map(json.loads, open(os.path.join(E165, "tasks.jsonl"), encoding="utf-8")):
        t, d = db.execute('SELECT TITLE, DESCRIPTION_CLEAN FROM "TASK" WHERE NAME = ?', (r["task"],)).fetchone()
        dev[r["task"]] = (t, d or "", r["gold"])
    w179 = {(r["set"], r["task"]): r for r in map(json.loads, open(E179, encoding="utf-8"))}
    methods = ["D", "N", "BD-3", "BD-10", "GD-3", "GD-10", "GW-10"]
    rows, report = [], []
    for label, fname in SETS:
        prior = [json.loads(l) for l in open(os.path.join(E165, fname), encoding="utf-8")]
        Q = unit(emb.encode([r["query"] for r in prior]))
        tot = Counter()
        for qi, r in enumerate(prior):
            title, text, gold = dev[r["task"]]
            ptr_all = set()
            for f in gold:
                ptr_all |= set(path_words(f))
                for nm in defines.get(f, ()):
                    ptr_all |= set(parts(nm)) | {nm}
            ptr = set(words(title + "\n" + text)) & ptr_all
            pw = set(words(r["query"]))
            lost = ptr - pw
            old = w179[(label, r["task"])]
            gd = np.argsort(-(D @ Q[qi]))
            bd = np.argsort(-bm.scores(r["query"]), kind="stable")
            gw = np.argsort(-(Wv @ Q[qi]))[:10]
            add = {"D": list(old["words"]), "N": list(old["bm25_names"]),
                   "BD-3": [names[i]["name"] for i in bd[:3]], "BD-10": [names[i]["name"] for i in bd[:10]],
                   "GD-3": [names[i]["name"] for i in gd[:3]], "GD-10": [names[i]["name"] for i in gd[:10]],
                   "GW-10": [code_words[i] for i in gw]}
            row = {"set": label, "task": r["task"], "query": r["query"], "lost": sorted(lost), "add": add}
            tot["pointers"] += len(ptr)
            tot["lost"] += len(lost)
            tot["gold"] += len(gold)
            for m, ws in add.items():
                bag = set(ws) | {p for w in ws for p in parts(w)}
                back = lost & bag
                row[m] = sorted(back)
                tot[m + " back"] += len(back)
                tot[m + " added"] += len(ws)
                tot[m + " useful"] += sum(1 for w in ws if w in ptr_all or set(parts(w)) & ptr_all)
                tot[m + " tasks"] += bool(back)
                if m in ("N", "BD-3", "GD-3", "BD-10", "GD-10"):
                    fs = set().union(*(nfiles.get(w, set()) for w in ws)) if ws else set()
                    tot[m + " gold"] += len(fs & set(gold))
            rows.append(row)
        report += [f"## {label} (100 tasks; {tot['pointers']} pointers in the developers' text, {tot['lost']} lost by the paraphrase)", "",
                   "| added | words | lost pointers back | tasks with ≥ 1 back | added words that point to the gold | gold files in the names' files |",
                   "|---|---|---|---|---|---|"]
        for m in methods:
            g = f"{tot[m + ' gold']} of {tot['gold']}" if m in ("N", "BD-3", "GD-3", "BD-10", "GD-10") else "—"
            report.append(f"| {m} | {tot[m + ' added'] / 100:.0f} | {tot[m + ' back']} ({tot[m + ' back'] / max(tot['lost'], 1):.1%}) | "
                          f"{tot[m + ' tasks']} | {tot[m + ' useful'] / max(tot[m + ' added'], 1):.0%} | {g} |")
        report.append("")
    with open(os.path.join(HERE, "step1.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ex = ["## Examples (Claude's paraphrases, the first 12 tasks)", ""]
    for r in [r for r in rows if r["set"] == SETS[0][0]][:12]:
        ex += [f"- **{r['task']}** {r['query'][:200]}",
               f"  - D: {', '.join(r['add']['D'])}",
               f"  - GD-3: {', '.join(r['add']['GD-3'])} · BD-3: {', '.join(r['add']['BD-3'])}",
               f"  - GW-10: {', '.join(r['add']['GW-10'])}",
               f"  - lost and brought back — D: {', '.join(r['D']) or '—'} · GD-10: {', '.join(r['GD-10']) or '—'} · GW-10: {', '.join(r['GW-10']) or '—'}", ""]
    text = "# exp17.12 step 1 — what each bridge brings back\n\n" + "\n".join(report + ex) + f"\ntotal {time.time() - t0:.0f} s\n"
    open(os.path.join(HERE, "step1.md"), "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
