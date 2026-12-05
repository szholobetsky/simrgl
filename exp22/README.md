# exp22 — one paragraph changed as asked: whole (W), patch (P), numbered sentences (N)

2026-12-04. For khors (`concepts/DOCUMENT_EDITOR.md`): before building "click a block → the model rewrites it",
which form of answer can a small model give for prose? `edit.py`, scores `results.md`, answers `runs/<model>/edit.json`.
13 requests to 3 Ukrainian paragraphs (Shakespeare theses; leaves, with two planted typos; a business email):
add a sentence, remove a mention, fix a number, fix typos, replace a word everywhere, shorten, make a list, change
the tone. FIM left out: it fills a gap between a prefix and a suffix and takes no request.

**Interim**: stopped by the system (low memory) after gemma3:1b, qwen3:1.7b, qwen3.5:2b and part of granite4.1:3b;
ministral-3:3b not run.

| model | W ok (auto) | W done | P applied | P ok | N |
|---|---|---|---|---|---|
| gemma3:1b | 2 / 13 | 7 / 13 | 7 / 13 | 3 / 13 | broken (see below) |
| qwen3:1.7b | 4 / 13 | 6 / 13 | 8 / 13 | 3 / 13 | broken |
| qwen3.5:2b | 8 / 13 | 11 / 13 | 9 / 13 | 4 / 13 | broken |

- **W (the whole paragraph) is the form**: qwen3.5:2b by reading ~10 / 13 right. The automatic "ok" is stricter
  than a reader: it also fails a model that fixed the planted typos while doing another task (W fixed them in
  "replace the word" and "add a question at the start" — useful). Real failures: "remove Macbeth's films" →
  "а «Макбета» не згадується" (nonsense left in); "simplify the last sentence" → only that sentence returned,
  unchanged; the phone number put into the wrong sentence (the meaning changed); a side change of a word nobody
  asked for (`відбиває` → `відбивається`). So W rewrites the whole and sometimes touches what was not asked —
  the person must see a word diff ("було / стало"), which Python can show.
- **P (OLD / NEW) is weak**: applied 7–9 / 13, right 3–4 / 13; the OLD fragment is often not exact (quotes
  dropped, words changed) — the same failure as patches in code.
- **N failed on my prompt, not measured yet**: the models copied the placeholder `N` from the example of form
  (`N: Вільям Шекспір…`) — the lesson of exp21 again (a placeholder is copied as a value). Some returned the whole
  paragraph numbered `[1] … [2] …` — a usable form, now accepted by the parser (qwen3.5:2b: 2 right). To try:
  **N2 = the whole paragraph with its sentence numbers kept** (`[1] …`, a new sentence `[+] …`, a deleted one
  `[3]` empty): the model writes as in W, Python sees exactly which sentences changed — W's strength with a
  checkable diff.

## F — the same patches, OLD found by letters from both ends (`fuzzy.py`, the author's idea)

OLD and the text reduced to letters and digits (no spaces, no punctuation), each letter kept with its place; a
span scored by the letters matching from OLD's start + from OLD's end (the middle may differ); ties broken by the
longest common run in the middle, then the length nearest OLD's; both edges must match ≥ 2 letters unless all of
OLD does; ≥ 30 % of OLD's letters; quotes at the edges and a « » pair cut in half are taken in. A paragraph is
hundreds of letters — every start × end pair is tried in milliseconds. Re-scored, no model called again:

| model | P applied | P ok | **F applied** | F ok |
|---|---|---|---|---|
| gemma3:1b | 7 / 13 | 3 / 13 | **13 / 13** | 4 / 13 |
| qwen3:1.7b | 8 / 13 | 3 / 13 | **11 / 13** | 4 / 13 |
| qwen3.5:2b | 9 / 13 | 4 / 13 | **10 / 13** | 4 / 13 |

- **The finder works**: in every answer read, it found the sentence the model meant.
- **But the patches themselves are wrong**: a small model does not keep OLD and NEW apart. It quotes OLD
  *already changed* (gemma: OLD with "38" for "37 → 38"; OLD with the typos already fixed, then NEW with a new
  typo, `здаєся`), puts the new sentence as NEW of an unrelated OLD (the first sentence replaced by the question
  instead of the question added before it), or gives several NEW lines for one OLD. Locating was half the
  problem; keeping "what was" and "what will be" apart is the other half, and the patch form asks the model for
  exactly that.
- So for prose at 1–2B the answer stays **W (the whole block)**. The finder is still useful: the same alignment by
  letters shows the person what W changed beside the request (a word diff, the side edits), and a strong model's
  patches in an agent can go through it.
- Memory (the author: "you are doing something wrong"): Ollama keeps a model 5 min after its last call, up to 3
  on a CPU — the runs went from model to model and piled them up. `exp21/run.py` now unloads the previous model
  when the model changes (`keep_alive: 0`) and the last one at exit.

## English (`edit_en.py` → `results_en.md`; the author: these models know little Ukrainian)

The same 3 paragraphs and 13 requests translated, English typos planted (`grean`, `yelow`); the checks of
"simplify the last sentence" and "less formal" now require a real change (the untouched text had passed them).
N replaced by **N2**: rewrite the paragraph keeping the sentence numbers `[1] …` (no example of form — the numbered
paragraph is the form). ok = done + every untouched sentence kept word for word.

| model | W ok | P ok | **F ok** | N2 ok |
|---|---|---|---|---|
| gemma3:1b | **5** / 13 | 2 | 3 | **5** |
| qwen3:1.7b | **7** / 13 | 5 | 5 | 3 |
| qwen3.5:2b | 8 / 13 | 9 | **10** / 13 | 4 |

- **The language decides the patch**: qwen3.5:2b's patches right 4 / 13 in Ukrainian, 9 / 13 in English
  (10 with the letters finder). In English the 2B model keeps OLD and NEW apart; W hardly depends on the language
  (8 / 13 in both).
- **The letters finder adds its share**: "replace pigments everywhere" — OLD quoted inexactly, not found exactly,
  found by letters, right. Where patches still fail (move the deadline: kept 0.33 — the patch rewrote other
  sentences; the list; one tone change) the edit itself is wrong, not its place.
- **N2 fails**: shown a numbered paragraph, the model copies it and forgets the request (`[2] [+]` put before the
  old sentence, 37 left as it was). The numbers pull it into copying. Dropped.
- **Size over form**: at 1–1.7B the whole block (W) is the safest; at 2B in English the patch with the letters
  finder is the best.
- For khors: the form of answer is chosen per model and language, not one for all; both go through one code —
  W replaced whole, F through the finder — and in both the person sees "було / стало" (W sometimes changes what
  was not asked).
