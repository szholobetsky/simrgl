# Opponents — harnesses for small local models (2026-11-05)

What 1bcoder (and boyan + magura as its search) can be compared against. Described from memory unless
marked checked — versions, prompts and sizes to be verified before a run. The criteria that matter for a
2-3B model (granite4.1:3b, exp15, exp17.16): a short system prompt, actions as plain text rather than native
tool calls (granite under pi's full prompt answered with an empty message, exp17.16 smoke run), few tools.

## Tried here

| harness | what it is | with small models here |
|---|---|---|
| **1bcoder** | our own: `ACTION:` lines, gates, `/flow`, scripts (`task_research`) | exp15 calc 15-17 / 18 (granite); exp17.16 smoke: names `dialect_duckdb.py` for 8674 |
| **pi-dev** | minimal agent, native tool calls (read, bash, edit, write), short prompt; has `pi mcp` (checked) | exp15 calc 13 / 18 (granite); exp15.1 wrote a working sqlfluff rule (gpt-oss:20b); exp17.16 smoke: granite answered empty under the full prompt, called `boyan terms` once the `docs` section was dropped |
| **aider** | chat-to-edit, repo map (tree-sitter names ranked by references), the model asks for files; no tool loop, shell only suggested | exp15 calc 18 / 18 (best); not a search agent — candidate arms `aider`, `aider+magura` |
| **little-coder** | small-model agent | per the author: works worse than pi |
| **nanocoder** | TS / Ink terminal agent (Nano Collective) | not found on this machine; prompt believed several k tokens — likely too long for granite |

## Fit small models (to try)

| harness | idea | why it fits |
|---|---|---|
| **mini-SWE-agent** (Princeton, SWE-agent team) | ~100 lines, bash only; one ```bash block a turn; ends on a fixed output word | short prompt, no native tool calls — the same principle as 1bcoder's ACTION; boyan / magura are plain commands. Being installed in a venv for exp17.16 |
| **Agentless** (UIUC) | not an agent: a pipeline — files from the repo structure -> classes / functions -> lines -> patch; each step a short closed question | its first three steps are exactly "find the place": structure-driven narrowing vs our vocabulary + history narrowing (`/flow boyan` + magura). A separate experiment, not an exp17.16 arm |

## Possible, risky for 3B

| harness | idea | risk |
|---|---|---|
| **smolagents** (Hugging Face) CodeAgent | actions as Python snippets | system prompt of several k tokens with examples |
| **gptme** | terminal agent, local models, tools as markdown code blocks | medium prompt |
| **llm** (Simon Willison) + tools | minimal tool loop | a toolkit rather than a coding agent |
| **AutoCodeRover** | SWE-bench agent searching by class / method APIs (structure search) | built for big models |

## Not for 3B

OpenHands, Cline / Roo, opencode, Goose, Codex CLI (`--oss`), Qwen Code — long prompts, many tools.

## Research neighbours (localization, for the dissertation)

Agentless (hierarchical localization), AutoCodeRover (AST search API), SWE-agent (agent-computer interface),
LocAgent / Moatless-tools (graph / specialised code search) — the place of boyan + magura: localization from
the project's own vocabulary and task history, not only the code's structure.
