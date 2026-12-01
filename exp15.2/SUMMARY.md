# exp15.2 — summary: small models write the rule when they are given the files

## Result

| model | what the program is | rule code | level 1: as pasted | level 2: minimal help | the reason |
|---|---|---|---|---|---|
| **granite4.1:3b** | SQLFluff, lints and fixes SQL | yes | no | **works** | one import missing (`SegmentSeekerCrawler`) |
| **ministral-3:3b** | SQL linting/validation | yes | no | **works** | its config keyword not in `get_configs_info()` — *its own answer gave that entry*, in a block the paste did not apply |
| qwen3.5:2b | vague ("SQL flaky", "database management") | yes | no | loads, **fails at run time** | `raise LintResult`, `anchor=raw`, a made-up `_get_identifier`, `.children` on a segment |
| qwen3:1.7b | a generic Python project | yes | no | no | copied AL06 almost verbatim (aliases only); no class docstring, which sqlfluff requires |
| lfm3:1.7b | **SQLFluff** (right) | — | — | — | the code degenerated into a repetition (`CrawlerCrawlerCrawler…`) |
| gemma3:1b | "a Flutter application" | — | — | — | nonsense |

"Works": `sqlfluff rules` lists the rule; it reports `customer_identifier` and `transactions_history`
and stays quiet on `cust_id`, `amount`, `tx`.

## What the answers say (read by hand)

- **granite4.1:3b** — `crawl_behaviour = SegmentSeekerCrawler({"identifier"})`, `len(context.segment.raw) > 8`:
  the same logic as pi's working rule in exp15.1. Registration in `get_rules()` right. Wrong: the
  alias `L011` (taken by AL01), the test turned round (the long name as pass, the short as fail).
- **ministral-3:3b** — the most complete answer: a configurable `max_identifier_length` (the config
  section `[sqlfluff:rules:identifier.length] max_identifier_length = 8`, the `get_configs_info()`
  entry), registration, a test file with pass and fail cases. Its rule crawls statements and collects
  identifiers recursively — works. Wrong: the alias `L011` again, `first_name` (10 letters) in a pass case.
- **qwen3.5:2b** — the right vocabulary used wrongly: throws `LintResult` as an exception, passes a
  string as the anchor, invents a helper.
- **qwen3:1.7b** — AL06 copied with new names: checks table aliases only.

The word checklist (`chat_rule.jsonl`) gave granite, qwen3.5, ministral and qwen3 all 8 of 8 — a
model naming every needed word is not a model writing working code.

## Conclusions

1. **A 3B model can write a real change in a real project when the files are put in front of it.**
   Two of six — granite4.1:3b and ministral-3:3b — wrote a sqlfluff rule that works after one or two
   lines of a person's help (an import; a config description ministral itself had written). With the
   same task and no files, gpt-oss:20b in 1bcoder did not write anything in 20 turns (exp15.1).
2. **So the split holds: the pantheon finds, a person or a strong model decides, a small model
   writes.** Finding was the wall in exp15.1; given AL06 and the group's `__init__.py`, the small
   model copies the pattern. This is 1bcoder's ground: manual control — `/read` the right files, ask —
   and the pantheon's search (Magura found the registration file triangulation missed; its neighbour
   is AL06).
3. **The line between 2B and 3B is sharp here.** The 2B and 1.7B models reproduced the words or the
   template, not the change; 1B did not understand the project.
4. **"Almost works" is the usual state.** Every working answer still needed a person: a missing
   import, a config entry, a wrong alias, a turned test. A check by running (lint the result) is
   what tells them apart, not reading the answer.

One task, one run a model, CPU: a first look, not a measurement with spread.
