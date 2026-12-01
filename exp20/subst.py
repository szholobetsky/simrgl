"""exp20 — a controlled degradation: only the project's terms are replaced, the rest of the text stays.

python subst.py sonar flink [--model ministral-3:3b --tag ministral3b] [--host http://panteon.local:11434]
  -> <p>/subst_<tag>.jsonl  (resumable; one model call per task, sequential — never parallel on panteon)

The author (2026-11-29): the retellings changed everything, so the base T_i was blurred and the
structure lost. Here a model sees the original (title + 800 characters of the description, as O) and
the list of its words that are the project's TERMS (terms2's definition), and gives for each word
three replacements a person who does not know the project might use:
  S_syn   synonym      another word or two meaning the same thing
  S_gen   generic      a broader, vaguer word for the kind of thing it is
  S_desc  description  a short phrase of 2-6 words saying what it is or does
Python puts them into the text mechanically (every occurrence of the word, whole words only), so the
structure of the query stays and only the terms are foreign. A replacement that still holds the term
(a shared stem) is sent back once or twice; what is left is recorded (`left`), the term then counts
as not lost (T_i is computed from the texts, as everywhere).
The substituting model (a 3B model; ministral-3:3b by default, Mistral) is not the family of the searching embedding (granite, IBM);
the circle "a general model hides, a general model finds" is still a threat, stated in the README.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request

from common import pdir, read_jsonl, append_jsonl, words
import bm25
from terms2 import project_terms

KINDS = {"S_syn": "synonym", "S_gen": "generic", "S_desc": "description"}
_TOK = re.compile(r"[A-Za-z][A-Za-z0-9_]*")

PROMPT = """Below is an issue from a software project's tracker and a list of words from it. These words are the project's own terms.
For each word, write how a person who does not know this project would name the same thing, in three ways:
- synonym: another word or two that mean the same thing;
- generic: a broader, vaguer word for the kind of thing it is;
- description: a short phrase of 2 to 6 words that says what it is or does.
None of the three may contain the word itself or any part of it. Keep the word's part of speech, so the replacement fits into the sentence in its place.
Answer with JSON only, one key per word, in this form:
{"word_1": {"synonym": "...", "generic": "...", "description": "..."}, "word_2": {"synonym": "...", "generic": "...", "description": "..."}}

Words: %s

Issue:
%s
"""


def call(host, model, prompt):
    body = json.dumps({"model": model, "prompt": prompt, "stream": False, "think": False, "format": "json",
                       "options": {"temperature": 0.2, "num_predict": 1500, "num_ctx": 4096}}).encode()
    for attempt in range(5):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(
                host + "/api/generate", body, {"Content-Type": "application/json"}), timeout=1200))
            return r.get("response", "")
        except Exception as e:
            print("  error:", e, "retry", attempt + 1, file=sys.stderr, flush=True)
            time.sleep(20 * (attempt + 1))
    raise RuntimeError("the model host does not answer")


def parse(text, toks):
    try:
        d = json.loads(text[text.index("{"):text.rindex("}") + 1])
    except Exception:
        return {}, ["not JSON"]
    low = {k.lower(): v for k, v in d.items() if isinstance(v, dict)}
    out, bad = {}, []
    for t in toks:
        v = low.get(t)
        if not v:
            bad.append(f"{t}: missing")
            continue
        out[t] = {}
        for k in KINDS.values():
            x = v.get(k, "")
            if isinstance(x, list):          # small models give several: the first one
                x = next((y for y in x if isinstance(y, str) and y.strip()), "")
            rep = " ".join(str(x).split())
            if not rep:
                bad.append(f"{t}: no {k}")
            elif set(words(rep)) & set(words(t)):
                bad.append(f"{t}: the {k} '{rep}' contains the word")
            out[t][k] = rep
    return out, bad


def replace(text, pairs, kind):
    for tok in sorted(pairs, key=len, reverse=True):
        rep = pairs[tok].get(kind) or tok
        text = re.sub(r"(?<![A-Za-z0-9_])" + re.escape(tok) + r"(?![A-Za-z0-9_])", rep, text, flags=re.I)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("projects", nargs="+")
    ap.add_argument("--model", default="ministral-3:3b")
    ap.add_argument("--tag", default="ministral3b", help="-> <p>/subst_<tag>.jsonl")
    ap.add_argument("--host", default="http://panteon.local:11434")
    a = ap.parse_args()
    for p in a.projects:
        past = bm25.Past(p)
        terms = project_terms(p, past)
        O = {r["task"]: r["text"] for r in read_jsonl(os.path.join(pdir(p), "queries2.jsonl")) if r["base"] == "O"}
        out = os.path.join(pdir(p), f"subst_{a.tag}.jsonl")
        done = {r["task"] for r in read_jsonl(out)} if os.path.exists(out) else set()
        todo = [t for t in sorted(O) if t not in done]
        print(p, len(terms), "terms; to do", len(todo), "done", len(done), flush=True)
        for i, t in enumerate(todo):
            t0 = time.time()
            text = O[t]
            toks = [w for w in dict.fromkeys(x.lower() for x in _TOK.findall(text)) if set(words(w)) & set(terms)]
            if not toks:
                append_jsonl(out, {"task": t, "toks": [], "pairs": {}, "texts": {b: text for b in KINDS},
                                   "check": {"retries": 0, "left": []}, "model": a.model, "seconds": 0})
                continue
            prompt = PROMPT % (", ".join(toks), text)
            pairs, bad = parse(call(a.host, a.model, prompt), toks)
            retries = 0
            while bad and retries < 2:
                retries += 1
                ans = json.dumps(pairs, ensure_ascii=False)
                pairs2, bad2 = parse(call(a.host, a.model, prompt + "\nYour previous answer was:\n" + ans
                                          + "\nIts problems: " + "; ".join(bad[:12])
                                          + ". Write the whole answer again following the rules.\n"), toks)
                if len(bad2) <= len(bad):
                    pairs, bad = pairs2, bad2
            texts = {b: replace(text, pairs, k) for b, k in KINDS.items()}
            append_jsonl(out, {"task": t, "toks": toks, "pairs": pairs, "texts": texts,
                               "check": {"retries": retries, "left": bad}, "model": a.model,
                               "seconds": round(time.time() - t0, 1)})
            print(f"{p} {len(done) + i + 1}/{len(O)} {t} {len(toks)} terms {time.time() - t0:.0f}s "
                  f"retries {retries}{' LEFT ' + str(len(bad)) if bad else ''}", flush=True)


if __name__ == "__main__":
    main()
