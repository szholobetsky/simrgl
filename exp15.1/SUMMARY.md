# exp15.1 — summary: a new sqlfluff rule, gpt-oss:20b, 1bcoder against pi

## 1. Result

| run | turns / calls | time | files changed | rule works |
|---|---|---|---|---|
| **pi** + gpt-oss:20b-32k | 38 calls | 2 h (the bench's limit; pi was still running lint) | 4 | **yes** |
| 1bcoder `coder2` | 20 turns (stopped) | 34 min | 0 | — |
| 1bcoder `coder2 --presearch` | 8 turns (an empty reply ended it) | 5 min | 0 | — |

**pi won this task, honestly.** Its rule `L999 [identifier_length]` reports
`customer_identifier` and `transactions_history` and stays quiet on `cust_id`, `amount`, `tx`. It found
how sqlfluff really registers rule groups — plugin entry points in `pyproject.toml`
(`[project.entry-points.sqlfluff]`) — added a group `rules/identifier/` and its entry point, and, as
a fallback, `rules/L999.py`, which sqlfluff loads from the rules folder without reinstalling. The
check works through the fallback: the new group would need `pip install` to be seen, and pi did not
run it (the editable install of the original stayed untouched).

**1bcoder with the same model did not start writing.** In 20 turns it read the right things — rule
AL01, AL06 (alias length: the nearest rule), `core/rules/base.py`, `rules/__init__.py` — but not
`rules/aliasing/__init__.py`, where a rule is registered, and spent six turns on `@RuleSet.register`:
sqlfluff 0.x–1.x, from the model's memory, not from the code it had read.

## 2. The path of each (by call, not by time)

- **pi:** 1–14 `ls -R`, `grep`, `find`, `sed -n` over the loader and the plugin hooks; **15** reads
  `rules/aliasing/__init__.py`; 16–19 `pyproject.toml` and the rules folder; **20** writes the group; 21–22 the rule and
  its entry point; 23–38 a test SQL, `sqlfluff lint`, fixing. One `edit` (old text → new text) broke
  the file — the docstring replaced the `def _eval` line — and pi rewrote the file whole.
- **1bcoder:** 1 `/search_code sqlfluff` (one word: CHANGELOG, README, dialects); 2 `ls -R`; 3–4
  `grep "class LintRule"`, `grep "class .*Rule"`; 5 AL01; 7 AL06; 9 `rules/__init__.py`;
  10 `grep "RULES" -n` failed (a 1bcoder fault, below); 11, 17 parts of `base.py`; 15–16
  `@RuleSet.register` in `src`, then in `..`; 18 `grep "ID"` — "identifier" read as an ID column.

By turns pi was ahead: it wrote on call 20, 1bcoder had nothing at turn 20. By time 1bcoder was
faster per turn (20 turns in 34 min; pi's 20 calls took ~90 min).

## 3. Search: what `/search_code` gives, and what Magura adds

`results/search_queries.txt` — 6 files a rule needs (AL06, `aliasing/__init__.py`,
`default_config.cfg`, `config_info.py`, `base.py`, RF05), how many land in the top 10:

| query | triangulate | Magura | both (files to look at) |
|---|---|---|---|
| the whole task | 1 | 1 | 2 (19) |
| its first sentence (with "to sqlfluff") | 2 | 2 | 4 (19) |
| granite4.1:3b's rewrite as an issue title | 2 | 3 | 4 (18) |
| **"add a new lint rule that reports identifiers longer than 8 characters"** | **4** | 3 | **5 (16)** |
| code words ("rule max identifier length config alias length") | 2 | 3 | 5 (19) |
| "names" instead of "identifiers" | 2 | 2 | 3 (17) |
| "names of tables, columns and functions" | 2 | 2 | 3 (15) |

- **The wording decides.** The project's name is in every file; instructions to the agent ("find
  how…, check with lint") pull in the CLI and the linter. The best query is ticket-like: what the
  program should do, no project name, no "how" — the index is built from past tasks. A small model's
  rewrite added "SQLFluff" and made it worse.
- **"identifier" is right for the search, wrong for the model.** In sqlfluff's code it is the lexical
  term (409 times in the rules folder; `IdentifierSegment`, RF05); "names" finds less. To the model it
  read as an ID column. → the search gets the code's word, the model the word with its meaning.
- **Triangulation never finds `rules/aliasing/__init__.py`** (where a rule registers) **nor AL06**
  (the rule to copy): the indexes know what past tasks changed, not where a new thing starts.
  **Magura** (`C:\Projects\magura`, `concepts/MAGURA.md` §14: task → glossary terms → the code names
  that carry them → the files that define and use them) **finds `aliasing/__init__.py` in all 7
  queries** (#2–#9). AL06 needs a word the task does not have (alias, length).
- `--presearch` ran the whole task as the query (1 of 6) — so that run says little about pre-search
  itself; the short query is now the bench's default.

## 4. The friction of 1bcoder with a strong, tool-trained model

1bcoder was built for small models: text `ACTION` lines, one command a turn, a gate that wants an
action every turn, edits as whole functions, a prompt full of rules. With gpt-oss — trained on native
tool calls — this layer is friction:

1. **Translation of tool calls.** gpt-oss calls `container.exec`, `repo_browser.search_code`;
   1bcoder translates them into `ACTION`s. Every gap in the translation cost turns: `grep -n` after
   the pattern failed ("grep: -n: No such file"), a range written `1 200` became two file names.
2. **One command a turn, a fixed set.** pi gives a free shell (`find | grep`, `sed -n`): through the
   loader and the plugin hooks gpt-oss itself reached the entry points in `pyproject.toml`.
3. **A prompt and a gate for small models.** "Write the whole function", "ACTION on its own line", an
   action every turn — they hold a small model; a model that plans on its own they slow down.
4. **Search.** The model called `/search_code` with one word ("sqlfluff", "Identifier"); it trusts
   its own `ls` / `grep`.

What 1bcoder has that pi, aider, opencode do not: manual control (a person prepares the context —
`/run` the error, `/read`, `/search_code`, `/watch` — and the model makes one edit), scripts with
checks between the steps, a Python gate, edits as whole definitions without line numbers (pi broke
its file with an old-text → new-text `edit` here), the pantheon's search (triangulation, Magura).

**Positioning.** 1bcoder is a harness for small local models and for the person who drives them. A
strong model trained on native tools is better served by pi / opencode / aider, where this layer of
translation is not needed. To meet such models 1bcoder can give them native tools (declare its
commands as `tools` in the request) — not built yet. With exp15: on calc (2–3B) 1bcoder beat pi
(17 vs 13 of 18, granite) but **aider beat both** (18 of 18) — so "1bcoder for small models" is
not "1bcoder is best for small models"; its own ground is manual control and supervision.

## 5. What the runs found in 1bcoder (fixed, 2026-10-30; the runs above used the code before)

- Groq through LiteLLM (the `invalid/` runs, none reached a result):
  `autoexit` from the agent file sent to the provider (400 "property 'autoexit' is unsupported");
  a native tool call the request did not declare refused (400 `tool_use_failed`) — now read from
  `failed_generation`; streamed, the refusal came as an error event inside a 200 stream and was
  dropped unseen — now shown, and the request asked again without streaming (and without streaming
  from then on); 429 (8 000 tokens a minute on the free tier) — now waited out as the provider says
  (`try again in 7.5s`, `461ms`); "Parsing failed" (Groq could not parse gpt-oss's output) — asked
  again.
- `/grep` took an option after the pattern as a path (`-R "RULES" -n src` → "No such file").
- agent `--watch`: a `/read` with a line range was not watched; now the file goes whole — without a
  map of definitions a range is a guess (gpt-oss took `base.py 950-1010` from memory).
- `repo_browser.search_code` (gpt-oss) now becomes our `/search_code`, not `/grep`.
- The bench's own check missed pi's rule at first (codes as `AL06` only, not `L999`; a missing
  pathspec `docs` kept new files out of the diff) — fixed, every run rechecked (`--recheck`).

## 6. Not measured yet

- 1bcoder again on this task with the fixes, the short pre-search query, and Magura's files; several
  runs per variant.
- aider on this task (on panteon: same model, same context).
- the explore budget and `smart_search` (`concepts/SMART_SEARCH.md`): Python, not the model, decides
  "enough reading" and hands over the files by role.
- 1bcoder with native tools for strong models.
- calc with `codex --watch` — whether the file current in every request gives 1bcoder what aider has.
