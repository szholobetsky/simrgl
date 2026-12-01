"""exp17.14 — boyan and magura: which goes first?

1bcoder's /flow boyan (exp17.13 v2) with models that may choose better — granite4.1:3b, ministral-3:3b — and
two orders against magura alone (exp17.9: the query + D-masks words, boyan as the fifth source):
  flow      the flow alone (as exp17.13): its final files
  B->M      study first: the walk, then magura on the query + the D-masks words + the words the model chose on
            its path + the first words of the last files it reached; the flow's files as a sixth list
  M->B      search first: magura as is; the walk starts from boyan's words for magura's top 10 files (the
            names holding them, their file names) instead of `boyan terms`; files the model confirms (DONE) go
            first, then magura's list
Measured: gold files in the final top 10 (and tasks with >= 1). The same 5 newcomer paraphrases as exp17.13.
The dot-path filter is off (as in exp17.9).

Run:  python order.py      (Ollama; one model at a time)
"""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
import os
import sys
import time
import urllib.request
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.environ.get("TEMP", "/tmp")
CUT = os.path.join(TMP, "exp16_plan", "cut")
WT = os.path.join(CUT, "sqlfluff")
FLOW = r"C:\Projects\1bcoder\_bcoder_data\flows\boyan.py"
E165 = os.path.join(HERE, "..", "exp16.5", "tasks_paraphrased.jsonl")
E179 = os.path.join(HERE, "..", "exp17.9", "tasks.jsonl")
MODELS = sys.argv[1:] or ["granite4.1:3b", "ministral-3:3b"]       # python order.py qwen3.5:2b — one more model
TAG = "" if not sys.argv[1:] else "_" + "_".join(m.replace(":", "-") for m in sys.argv[1:])
TASKS = ["8659", "8513", "8658", "8647", "8617"]
TOP = 10
LEAF_WORDS = 5

sys.path[:0] = [r"C:\Projects\boyan", r"C:\Projects\magura", r"C:\Projects\simargl"]
spec = importlib.util.spec_from_file_location("_flow_boyan", FLOW)
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


class Chat:
    def __init__(self, model):
        self.model, self.calls, self.messages, self._role = model, 0, [], ""

    def _sep(self, t):
        print(f"--- {t} ---")

    def _stream_chat(self, msgs):
        self.calls += 1
        body = {"model": self.model, "messages": msgs, "stream": False, "options": {"temperature": 0, "num_ctx": 4096}}
        if self.model.startswith("qwen3"):
            body["think"] = False
        req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        text = json.load(urllib.request.urlopen(req, timeout=900))["message"]["content"]
        print("llm:", text.strip()[:400])
        return text


def main():
    from boyan.search import Index
    from boyan.text import path_words
    from magura import triangulate as T
    T.hidden = lambda path: False
    os.chdir(WT)
    ix = Index(os.path.join(WT, ".boyan", "past"))
    ix.meta = copy.deepcopy(ix.meta)
    ix.meta["neighbours"] = {"kind": "bm25"}
    base = {"store": os.path.join(WT, ".simargl"), "project": "default", "gamayun": os.path.join(CUT, "gamayun_home", "past"),
            "map": os.path.join(WT, ".svitovyd", "map.txt"), "glossary": None, "notes": []}
    prior = {r["task"]: r for r in map(json.loads, open(E165, encoding="utf-8"))}
    w179 = {r["task"]: r for r in map(json.loads, open(E179, encoding="utf-8")) if r["set"] == "Claude's paraphrases"}

    def magura(q, extra_words, boyan_files, flow_files=None):
        runners = {"boyan": lambda *a, _l=boyan_files: [{"file": f, "score": 1.0, "why": "boyan"} for f in _l]}
        tools = ["simargl", "gamayun", "svitovyd", "boyan"]
        if flow_files:
            runners["flow"] = lambda *a, _l=flow_files: [{"file": f, "score": 1.0, "why": "flow"} for f in _l]
            tools.append("flow")
        tri = T.triangulate(q + "\n" + " ".join(extra_words), WT, sources=dict(base, remote=runners),
                            tools=tools, top=TOP, singles=0)
        return [x["file"] for x in tri["fused"] if not x.get("gone")][:TOP]

    def walk(chat, q, start=None):
        real = F._boyan
        if start is not None:                    # M->B: the first step's words come from magura's files
            first = [True]

            def patched(args, project):
                if first[0] and args[0] == "terms":
                    first[0] = False
                    out = "TERMS: " + " ".join(start)
                    print("-> (magura's files) " + out)
                    return out, ""
                return real(args, project)
            F._boyan = patched
        try:
            return F.boyan_flow(chat, q, project="past")
        finally:
            F._boyan = real

    rows = []
    for model in MODELS:
        for t in TASKS:
            r = prior[t]
            q, gold = r["query"], set(r["gold"])
            old = w179[t]
            s = ix.search(q, k=50, with_words=False)
            bfiles = [x["file"] for x in s["files"]]
            row = {"model": model, "task": t, "gold": sorted(gold), "magura": old["bm25"]}
            # ── B->M: the walk first
            chat, buf, t0 = Chat(model), io.StringIO(), time.time()
            with contextlib.redirect_stdout(buf):
                res = walk(chat, q)
            chosen = [w for p in res["path"] for w in p]
            extra = old["words"] + chosen + res["words"][:LEAF_WORDS]
            row["flow"] = res["files"][:TOP]
            row["B->M"] = magura(q, extra, bfiles, res["files"])
            row["bm_log"], row["bm_path"], row["bm_words"] = buf.getvalue(), res["path"], extra
            row["bm_calls"], row["bm_seconds"] = chat.calls, round(time.time() - t0, 1)
            # ── M->B: magura first, the walk from its files
            top = old["bm25"]
            names = Counter(n for f in top for n, fs in ix.files.items() if f in fs)
            stems = [path_words(f)[-1] for f in top if path_words(f)]
            start = list(dict.fromkeys([n for n, _ in names.most_common(10)] + stems))[:20]
            chat, buf, t0 = Chat(model), io.StringIO(), time.time()
            with contextlib.redirect_stdout(buf):
                res2 = walk(chat, q, start)
            first = res2["files"] if res2.get("confirmed") else []
            row["M->B"] = list(dict.fromkeys(first + top))[:TOP]
            row["mb_log"], row["mb_path"], row["mb_confirmed"] = buf.getvalue(), res2["path"], bool(first)
            row["mb_calls"], row["mb_seconds"] = chat.calls, round(time.time() - t0, 1)
            rows.append(row)
            h = lambda v: len(gold & set(row[v]))
            print(f"{model:16s} {t}  magura {h('magura')}  flow {h('flow')}  B->M {h('B->M')}  M->B {h('M->B')}  "
                  f"/{len(gold)}   B->M words: {' '.join(chosen)}", flush=True)
    with open(os.path.join(HERE, f"runs{TAG}.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    ng = sum(len(prior[t]["gold"]) for t in TASKS)
    hit = lambda row, v: len(set(row["gold"]) & set(row[v]))
    out = ["# exp17.14 — which goes first, boyan or magura (5 newcomer paraphrases)", "",
           "Gold files in the final top 10 (sum of 15) · tasks with ≥ 1 (of 5)", "",
           "| model | magura alone | flow alone | B→M (walk, then magura with its words) | M→B (magura, then the walk from its files) |",
           "|---|---|---|---|---|"]
    for model in MODELS:
        rs = [x for x in rows if x["model"] == model]
        out.append(f"| {model} | " + " | ".join(
            f"{sum(hit(x, v) for x in rs)} / {ng} · {sum(1 for x in rs if hit(x, v))}" for v in ("magura", "flow", "B->M", "M->B")) + " |")
    out += ["", "## Per task", ""]
    for x in rows:
        out.append(f"- **{x['model']} · {x['task']}** magura {hit(x, 'magura')} · flow {hit(x, 'flow')} · B→M {hit(x, 'B->M')} · "
                   f"M→B {hit(x, 'M->B')} of {len(x['gold'])} — B→M path: {' -> '.join(' '.join(p) for p in x['bm_path']) or '(none)'}; "
                   f"M→B path: {' -> '.join(' '.join(p) for p in x['mb_path']) or '(none)'}{' (DONE)' if x['mb_confirmed'] else ''}")
    text = "\n".join(out)
    open(os.path.join(HERE, f"results{TAG}.md"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
