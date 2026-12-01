# exp16.5 — does a translator from a user's words to the project's help magura find the files?

**What it is about.** A person asks about a change in their own words; the project calls the same
thing by its own names. The search tools of the pantheon (magura: simargl + gamayun + svitovyd) find
the right files when the words match. exp16.5 checks, on the 100 latest real tasks of sqlfluff,
whether translating the question into the project's words first — with the word2vec translator of
exp16.4 (D-masks: trained on the code and on past tasks paired with the code of the files they changed)
— brings more of the files the task really changed into magura's top 10.

**Why.** It decides whether such a translator belongs in the product (a preprocessing step of magura,
a model built by simargl at index time), for which sources, and for which users: developers who write
in the project's words, or newcomers who do not.

**How** (details: PLAN.md). A time split with no leak: a worktree of the code before the 100 tasks,
every index and the translator built on the past only. Three kinds of queries:

1. the tasks as written by the developers;
2. the same tasks paraphrased by Claude into a newcomer's words (no code names, no rule codes, no jargon);
3. the same tasks paraphrased by a small local model (qwen2.5-coder:3b) with the same rules.

Each query goes to magura twice — as it is, and with its 10 translated words — and the found files are
compared with the files the task changed.

**Status (2026-11-04).** Done — all three parts and a baseline rubric measure. Results and conclusions:
SUMMARY.md.

## Files

| file | what |
|---|---|
| `PLAN.md` | the plan: why, setup, parts, hypotheses, threats |
| `SUMMARY.md` | results and conclusions (part 1 now; parts 2–3 when done) |
| `last100.py` | builds the cut, the past database, the indexes and the D model (reused if built), runs magura on raw vs translated queries; `--queries <jsonl> --name <n>` for paraphrases |
| `paraphrase_llm.py` | part 3: paraphrases by a local model through Ollama (resumable) |
| `paraphrased.jsonl` | part 2: Claude's paraphrases of the 100 tasks |
| `results.txt`, `tasks.jsonl` | part 1: the table, per task the gold, the expansion, the found files |
| `results_<name>.txt`, `tasks_<name>.jsonl` | parts 2 (`paraphrased`) and 3 (`qwen`) |
| `paraphrased_qwen2.5_coder_3b_instruct.jsonl` | part 3: qwen's paraphrases, with seconds and tokens per task |
| `results_rubric.txt` | the folder as a rubric: is the folder of most changed files among magura's first folders |

The cut, the past database and the indexes live in `%TEMP%\exp16_plan\cut` (rebuilt by `last100.py` if
missing). Needs: the cleaned copy of the sqlfluff task database (`%TEMP%\exp16_plan\units.db`, from
`mokosh clean`), the exp16.1 clone, gensim, Ollama with granite-embedding:30m, magura installed.

## Run

```
python last100.py                                              # part 1
python last100.py --queries paraphrased.jsonl --name paraphrased   # part 2
python paraphrase_llm.py --limit 5                             # part 3: timing check, then without --limit
python last100.py --queries paraphrased_qwen2.5_coder_3b.jsonl --name qwen
```
