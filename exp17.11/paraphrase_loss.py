"""exp17.11, aside — what a paraphrase loses that no translator brings back.

For each of exp16.5's 100 future tasks: the developers' text vs Claude's newcomer paraphrase (and qwen's).
A "pointer" = a word of the developers' text that points to the gold files: a path word of a gold file or a
part of a name a gold file defines (the svitovyd map). Each pointer is
  kept       the paraphrase has it
  recovered  not in the paraphrase, but boyan's D-masks words or its three names bring it back (exp17.9)
  lost       neither
Prints the most often lost pointers, the paraphrase words that stood in their place (the words of the
paraphrase that the developers' text does not have), and a few tasks side by side.

Run:  python paraphrase_loss.py
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [r"C:\Projects\boyan"]
from boyan import corpus                             # noqa: E402
from boyan.text import parts, path_words, words      # noqa: E402

TMP = os.environ.get("TEMP", "/tmp")
WT = os.path.join(TMP, "exp16_plan", "cut", "sqlfluff")
DB = os.path.join(TMP, "exp16_plan", "units.db")
E165 = os.path.join(HERE, "..", "exp16.5")
E179 = os.path.join(HERE, "..", "exp17.9", "tasks.jsonl")
SETS = [("Claude's paraphrases", "tasks_paraphrased.jsonl"), ("qwen's paraphrases", "tasks_qwen.jsonl")]


def main():
    defines, _ = corpus.read_map(os.path.join(WT, ".svitovyd", "map.txt"))
    db = sqlite3.connect(DB)
    dev = {}
    for r in map(json.loads, open(os.path.join(E165, "tasks.jsonl"), encoding="utf-8")):
        t, d = db.execute('SELECT TITLE, DESCRIPTION_CLEAN FROM "TASK" WHERE NAME = ?', (r["task"],)).fetchone()
        dev[r["task"]] = (t, d or "", r["gold"])
    w179 = {(r["set"], r["task"]): r for r in map(json.loads, open(E179, encoding="utf-8"))}
    report = []
    for label, fname in SETS:
        lost, kept, rec, stand_in = Counter(), Counter(), Counter(), defaultdict(Counter)
        examples = []
        for r in map(json.loads, open(os.path.join(E165, fname), encoding="utf-8")):
            title, desc, gold = dev[r["task"]]
            dw = set(words(title + "\n" + desc))
            pointers_of_gold = set()
            for f in gold:
                pointers_of_gold |= set(path_words(f))
                for name in defines.get(f, ()):
                    pointers_of_gold |= set(parts(name)) | {name}
            ptr = dw & pointers_of_gold
            pw = set(words(r["query"]))
            old = w179.get((label, r["task"]), {})
            back = set(old.get("words", [])) | set(old.get("bm25_names", []))
            new_words = pw - dw
            lost_here = []
            for w in ptr:
                if w in pw:
                    kept[w] += 1
                elif w in back:
                    rec[w] += 1
                else:
                    lost[w] += 1
                    lost_here.append(w)
                    for x in new_words:
                        stand_in[w][x] += 1
            if lost_here:
                examples.append((len(lost_here), r["task"], title, r["query"], sorted(lost_here), sorted(back & ptr - pw)))
        n = sum(kept.values()) + sum(rec.values()) + sum(lost.values())
        report += [f"## {label}", "",
                   f"pointers in the developers' text: {n} — kept {sum(kept.values())} ({sum(kept.values()) / n:.0%}), "
                   f"recovered by D-masks / names {sum(rec.values())} ({sum(rec.values()) / n:.0%}), "
                   f"lost {sum(lost.values())} ({sum(lost.values()) / n:.0%})", "",
                   "most often lost: " + ", ".join(f"{w} {k}" for w, k in lost.most_common(40)), "",
                   "recovered: " + ", ".join(f"{w} {k}" for w, k in rec.most_common(25)), ""]
        examples.sort(reverse=True)
        for k, task, title, q, lw, rw in examples[:8]:
            report += [f"- **{task}** «{title}»", f"  - paraphrase: {q[:400]}",
                       f"  - lost: {', '.join(lw)}" + (f" · recovered: {', '.join(rw)}" if rw else ""), ""]
    text = "\n".join(report)
    open(os.path.join(HERE, "paraphrase_loss.md"), "w", encoding="utf-8").write(
        "# exp17.11 aside — what a paraphrase loses that no translator brings back\n\n" + text + "\n")
    print(text)


if __name__ == "__main__":
    main()
