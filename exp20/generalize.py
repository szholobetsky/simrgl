"""exp20 step 2 — G: each test task told without the project's own terms, by a local model.

python generalize.py sonar [flink ...] [--model qwen3.6:35b-a3b] [--host http://panteon.local:11434]
Two prompts per task: the title alone, then the description (the title given for context only).
The instructions are an identical prefix in every call (Ollama keeps the computed prefix).
Checks per answer: not empty, not the prompt's own text, no code-shaped token (CamelCase, '_',
an issue key, a dotted or file name). A failed answer is asked again, at most twice, with the
tokens it still had; the last answer is kept and marked.
Resumable: exp20/<project>/generalized.jsonl, tasks already there are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request

from common import pdir, tests, read_jsonl, append_jsonl, code_shaped

RULES = """You rewrite software issue reports so that a person who has never seen this software product could have written them.

Rules:
- Replace every term specific to this product with a general, everyday word or phrase: the product's own name and the names of its editions, components, modules, screens, pages, widgets, features, settings, properties, classes, methods, functions, variables, files, folders, APIs, commands, error codes and internal jargon.
- Do not write anything that looks like code: no CamelCase, no underscores, no dotted names, no file names, no paths, no issue keys, no version numbers.
- You may keep the names of widely known programming languages and technologies (for example a language, a database or a protocol everyone knows).
- Keep the meaning: what is wrong or what is wanted must stay the same. Do not add facts. Do not explain.
- Keep about the same length.
- Answer with the rewritten text only: no introduction, no quotes, no labels.
"""

P_TITLE = RULES + "\nRewrite this issue title (one line):\n"
P_DESC = RULES + "\nRewrite this issue description. The title is given only for context; do not repeat it.\n"


# style "plain" (2026-11-28, the author: "перекажи простими словами", almost natural): no rules about
# terms, no checks, no retries: what a small model does with a plain request
PLAIN_TITLE = "Retell this issue title in simple words. Answer with one line only.\n\n"
PLAIN_DESC = ("Retell this issue description in simple words. The title is given only for context; "
              "do not repeat it. Answer with the retold text only.\n\n")


# style "synonym" (2026-11-28, the author: "переклад із поганими синонімами"): every term replaced
# by a wrong synonym on purpose, the way someone who confuses the terms would say it; no checks
SYN_RULE = ("Rewrite this {what} the way a person who confuses the terms would write it: replace every "
            "technical term and every name of a part of the software with a wrong synonym, a different "
            "word with a related but not the same meaning. Do not keep any of the original terms. "
            "Keep everything else. ")
SYN_TITLE = SYN_RULE.format(what="issue title") + "Answer with one line only.\n\n"
SYN_DESC = (SYN_RULE.format(what="issue description") + "The title is given only for context; "
            "do not repeat it. Answer with the rewritten text only.\n\n")


def call(host: str, model: str, prompt: str, num_predict: int) -> tuple[str, dict]:
    body = json.dumps({"model": model, "prompt": prompt, "stream": False, "think": False,
                       "options": {"temperature": 0.2, "num_predict": num_predict,
                                   "num_ctx": 4096}}).encode()
    for attempt in range(5):
        try:
            req = urllib.request.Request(host + "/api/generate", body,
                                         {"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=1200))
            text = r.get("response", "").strip()
            text = re.sub(r"^(title|description|rewritten[^:]*)\s*:\s*", "", text, flags=re.I).strip()
            text = text.strip('"').strip()
            return text, {"eval": r.get("eval_count", 0), "sec": r.get("total_duration", 0) / 1e9}
        except Exception as e:  # network blip: wait and retry
            print("  error:", e, "retry", attempt + 1, file=sys.stderr, flush=True)
            time.sleep(20 * (attempt + 1))
    raise RuntimeError("the model host does not answer")


def problems(text: str, prompt_text: str) -> list[str]:
    if not text:
        return ["empty"]
    if text.strip() == prompt_text.strip():
        return ["copied the input"]
    if "Rules:" in text or "Rewrite this" in text:
        return ["copied the instructions"]
    return code_shaped(text)


def one(host, model, base, original, max_tokens, retry=True):
    if not original.strip():
        return "", {"retries": 0, "left": []}
    prompt = base + original
    text, info = call(host, model, prompt, max_tokens)
    retries = 0
    bad = problems(text, original)
    while retry and bad and retries < 2:
        retries += 1
        fix = (prompt + "\n\nYour previous answer was:\n" + text +
               "\n\nIt still contains: " + ", ".join(bad[:10]) +
               ". Write it again following the rules.\n")
        text, info = call(host, model, fix, max_tokens)
        bad = problems(text, original)
    return text, {"retries": retries, "left": bad, "sec": info["sec"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("projects", nargs="+")
    ap.add_argument("--model", default="qwen3.6:35b-a3b")
    ap.add_argument("--host", default="http://panteon.local:11434")
    ap.add_argument("--style", choices=["general", "plain", "synonym"], default="general")
    ap.add_argument("--tag", default="", help="output generalized_<tag>.jsonl")
    a = ap.parse_args()
    pt, pd = {"plain": (PLAIN_TITLE, PLAIN_DESC), "synonym": (SYN_TITLE, SYN_DESC)}.get(
        a.style, (P_TITLE, P_DESC))
    retry = a.style == "general"
    for project in a.projects:
        out = os.path.join(pdir(project), f"generalized_{a.tag}.jsonl" if a.tag else "generalized.jsonl")
        done = {r["task"] for r in read_jsonl(out)}
        todo = [t for t in tests(project) if t["task"] not in done]
        print(project, "to do", len(todo), "done", len(done), flush=True)
        for i, t in enumerate(todo):
            t0 = time.time()
            g_title, it = one(a.host, a.model, pt, t["title"], 120, retry)
            desc_in = "Title: " + t["title"] + "\nDescription:\n" + t["desc"] if t["desc"] else ""
            g_desc, idesc = one(a.host, a.model, pd, desc_in, 500, retry)
            append_jsonl(out, {"task": t["task"], "title": g_title, "desc": g_desc,
                               "check_title": it, "check_desc": idesc, "model": a.model, "style": a.style,
                               "seconds": round(time.time() - t0, 1)})
            print(f"{project} {len(done) + i + 1}/{len(done) + len(todo)} {t['task']} "
                  f"{time.time() - t0:.0f}s retries {it['retries']}/{idesc['retries']}"
                  f"{' LEFT ' + str(it['left'] + idesc['left']) if it['left'] or idesc['left'] else ''}",
                  flush=True)


if __name__ == "__main__":
    main()
