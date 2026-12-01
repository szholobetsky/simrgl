# exp15.2 — plan

## Done (2026-10-30)

- The chat test on six small models (granite4.1:3b, qwen3.5:2b, ministral-3:3b, lfm3:1.7b, qwen3:1.7b,
  gemma3:1b): the tree and "what is this program", the four files, "how do I add the rule".
- The paste check, levels 1 (as pasted) and 2 (a person's minimal help). Results in `SUMMARY.md`.

## Next

1. **Bigger, still local models (4B, up to ~5 GB)** — the user's expectation is there, not in 1–2B:
   nemotron-3-nano:4b, lfm2.5:8b (5 GB), qwen2.5-coder:7b-instruct (4.7 GB), gemma3:4b, ministral-3:8b
   (6 GB — over the line). Same script, same checks.
2. **Three runs a model** — one run says little; the 2B models may differ run to run.
3. **Apply the whole answer, not only the rule file** — the config section, the `get_configs_info()`
   entry, the test file the answer gives, then the group's own rule tests (`std_rule_cases`) for the
   new rule: does the model's test pass with the model's rule?
4. **The same in an agent, with the files given** — `/watch` the four files (1bcoder `--watch`), the
   agent writes the rule with `/save_code` and registers it with `/replace_def get_rules`; the check
   by lint as here. The step from "tells how" to "does it".
5. **The chain without a person choosing the files** — `smart_search` / `magura triangulate` gives the
   candidates (22 files, 5 of the 6 needed; AL06 only as a neighbour), the small model gets the top
   ones: does it still write the rule when the context also holds files it does not need?
6. **Other tasks** — a new config option, a new dialect keyword, a rule in another group — so that
   "a 3B model writes a change from a pattern" is not one sqlfluff rule.
7. **The answer's quality, not only "works"** — the alias collision (`L011`), the turned test, the
   config naming: a short rubric a person (or jev) fills.
