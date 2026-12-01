# exp16.5 — PLAN

## Why

The pantheon's search (magura's triangulation over simargl, gamayun, svitovyd) finds the files a task
changes when the task is written in the project's words. A newcomer does not know those words: "too
long names should complain" instead of "AL06 max_alias_length". exp16.2–16.4 looked for a translator
from the user's language into the project's, on 14 hand-made plain-language tasks:

- a translator built from the rule docstrings (exp16.2) reached 10/14 — but biased: its pairs were
  extracted knowing where the answers live;
- simargl's own indexes (history + code) 6/14 (two lists, 10 slots);
- word2vec on the history (exp16.3) 3–4/14 — the history names a rare concept once;
- word2vec on the code + bags of a task's words with the code words of the files it changed
  (exp16.4, **D**), guessing each masked query word from the others (**masks**): 5/14 — the best
  unbiased translator, it brings the rule's words (`alias`, `max_alias_length`) but not to the top.

14 tasks are too few, and they are synthetic. exp16.5 takes real tasks, a time split that leaks
nothing, and asks whether D-masks helps magura find the changed files — for a task written by the
project's developers, and for the same task told in a newcomer's words.

## Setup — common to all parts

- **Project**: sqlfluff; task database from mokosh, texts cleaned by `mokosh clean` (exp16.3).
- **Test**: the 100 tasks with the latest first commit (2026-09-09 … 2026-10-08).
- **Cut**: a git worktree at the clone's last commit before the first test task. Everything the
  search knows is built on the past only: the database without any commit from the cut on (4 246
  tasks), the svitovyd map of the worktree, a gamayun ontology, a simargl index of past tasks
  (granite-embedding:30m), and the D model (worktree code + past task bags). Nothing is written into
  the person's registries (temporary home for svitovyd and simargl, `GAMAYUN_HOME`).
- **Gold**: every file the test task changed (the commits linked to it).
- **Search**: magura `triangulate` (simargl + gamayun + svitovyd, equal RRF k = 60), the fused top 10
  and each source's own top 10.
- **Translation**: D-masks on the first 40 words of the query — each word masked in turn, CBOW guesses
  it from the others, the guesses summed, only words of today's code kept, the top 10 appended to the
  query.
- **Measures**: gold files in the top 10 (sum over tasks), tasks with at least one, mean recall@10;
  recall over the gold files that existed at the cut (a file the task created cannot be found); per
  task better / worse / same with the translation (sign test); the share of the query's words that are
  names of today's code (svitovyd map) — how "project-like" a query is.

## Parts

| part | queries | what it checks |
|---|---|---|
| 1 | the tasks as written (TITLE + DESCRIPTION_CLEAN) | the translation on real tasks, written by the developers in the project's words |
| 2 | paraphrases by Claude (`paraphrased.jsonl`): 1–2 sentences, no code names, no rule codes, no setting or file names, no tool jargon (grammar, segment, dialect, fixture, rule…); products and SQL words the user types kept. Input: the title + the first 450 characters of the cleaned description; the changed files not shown | a newcomer's question — the situation the translator is for |
| 3 | paraphrases by qwen2.5-coder:3b (`paraphrase_llm.py`), the same rules and input, one task per call, the instructions as an identical prefix, num_predict ≤ 1000 | a paraphrase not written by a strong model that knows sqlfluff; what a local model in the pipeline would produce |

Part 1 is done (SUMMARY.md). Parts 2 and 3 reuse the cut, the indexes and the D model; only the
queries change.

## Hypotheses and expectations

- **H1 — the paraphrases are less project-like.** The share of code names among the query's words
  falls from the original tasks to Claude's paraphrases; qwen's falls less (a 3B model tends to copy
  identifiers from the input).
- **H2 — a newcomer's words cost recall.** On paraphrases every source finds fewer gold files than on
  the originals; svitovyd (it matches words to identifiers) loses most, simargl (an embedding of past
  tasks, meaning over words) least.
- **H3 — the translator matters where the words are missing.** D-masks gains more on paraphrases than
  on the originals (part 1: +5 files, 9 better / 5 worse, within chance), mostly through svitovyd; it
  recovers part of H2's loss, not all of it.
- **H4 — the translation is per source.** As in part 1, the appended words help the lexical source
  (svitovyd) and hurt the embedding (simargl); translating for svitovyd only (simargl and gamayun on the
  query as it is) is the best fusion — checked offline from the saved per-source lists.
- **H5 — qwen's paraphrases lie between** the originals and Claude's in project-likeness and in recall.

What would refute: paraphrases scoring as high as the originals (then the test tasks were not hard
for a reason of vocabulary); the translation gaining nothing on paraphrases (then D-masks, as it is,
is not the bridge — the next candidate is the translator as a fifth source of triangulation:
guessed names → the files defining them).

## Threats to validity

- 100 tasks: differences of a few files are within chance; read the sign test, not the sums.
- Claude's paraphrases come from a model that knows sqlfluff better than a newcomer — they may keep
  the meaning too well (or avoid the words too carefully); qwen's are the counterweight.
- The gold is "every file the task changed": a task over many files (3 tasks over 40) weighs more in
  the sums; recall per task evens it.
- One test commit is in the cut (`--before` took the commit of the earliest test task itself); one task.
- simargl's index of past tasks is built from the raw descriptions (not the cleaned ones); queries are
  cleaned — the same for every part.
