# exp15.2 — small models in chat: given the files, can they write the rule?

**Question.** exp15.1 showed that small models cannot *find* how sqlfluff writes and registers a rule
(even gpt-oss:20b in 1bcoder did not in 20 turns). Split the job: the files are found for them (by a
person, or by the pantheon — Magura finds the registration file, its neighbour is the rule to copy);
can a 1–3B model, in a plain chat, *write* the new rule from them?

**Task** (the same as exp15.1): a sqlfluff rule that reports identifiers (names of tables, columns,
aliases, functions) longer than 8 characters.

## Setup

1bcoder chat, no agent, no edits (`bench/bench_chat_rule.py`), in a read-only copy of sqlfluff 4.4.0:

1. `/tree . -d 1 ctx` — "What is this program and what does it do? Answer in 3-5 sentences."
2. `/read` the four files a new rule needs: `rules/aliasing/AL06.py` (the near rule: alias length),
   `rules/aliasing/__init__.py` (the group: `get_rules()`, `get_configs_info()`), lines 423–441 of
   `core/default_config.cfg` (the aliasing section), `test/fixtures/rules/std_rule_cases/AL06.yml`
   — then: "how do I add a new rule … Write the code of the new rule file, say in which file and how to
   register it, what to add to the configuration, and give a test case."

Context 8192, `num_predict` 2000, thinking off; local Ollama on CPU; one run a model.
Models: granite4.1:3b, qwen3.5:2b, ministral-3:3b, lfm3:1.7b, qwen3:1.7b, gemma3:1b.

**Checks.**
- `results/chat_rule.jsonl` — a word checklist over the answer (BaseRule, _eval, LintResult, crawler,
  a length test, registration, config, a test). It over-rates: a model can name every word and still
  write wrong code. Kept for the record; the verdict is the paste check.
- `bench/paste_check.py` → `results/paste_check.jsonl` — the answer's rule code, unchanged, in a fresh
  clone of sqlfluff, registered in the aliasing group as the answer says, then `sqlfluff rules` and
  `sqlfluff lint --rules <code>` on `SELECT customer_identifier, amount FROM transactions_history`
  (must report) and `SELECT cust_id, amount FROM tx` (must not) — the check pi's rule passed in exp15.1.
  - **level 1**: the code as pasted;
  - **level 2**: a person's minimal help — the standard imports the code uses but forgot, and the
    rule's config keyword described in the group's `get_configs_info()` (sqlfluff refuses a keyword it
    has no description of).

## Folders

| | |
|---|---|
| `bench/bench_chat_rule.py` | the chat test |
| `bench/paste_check.py` | the paste check, levels 1 and 2 |
| `runs/<model>/` | `script.txt`, `log.txt`, `answer_program.md`, `answer_rule.md` |
| `results/` | `chat_rule.jsonl` (word checklist), `paste_check.jsonl` (paste check) |

Plan and what comes next: `PLAN.md`. Results: `SUMMARY.md`.

## Reproduce

```
python bench/bench_chat_rule.py granite4.1:3b qwen3.5:2b ministral-3:3b lfm3:1.7b qwen3:1.7b gemma3:1b
python bench/paste_check.py
```
