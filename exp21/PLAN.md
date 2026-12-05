# exp21 — Is the "office documents for small models" idea alive? A resume, strict black and white

2026-12-03. Before building any connector (the author: "no combine built blind"): one concept, measured on a
scale of model sizes.

## The concept under test

**A flow: Python organizes, the model writes the body of one section per call.** Python writes the section
names, puts the pieces together, writes the `.odt` (one built-in preset "strict", standard library only:
`md2odt.py`), LibreOffice headless makes the PDF, Python counts the pages. The model never sees XML or styles.

Control: **W** = the same resume in one call (what a proc after a chat answer would get). **S** = the flow.

The risk is only the model: the Python side is deterministic and is checked once on a hand-written gold
resume (`gold/uk.md` → `.odt` → 1 page, dates right-aligned by a tab stop).

## Input

One fictional person's raw notes (`cases.py`), Ukrainian and English, with traps: the graduation year is not
given, the Python level is not given, hobbies that do not belong in a strict resume.

## Models (this computer, Ollama, temperature 0, num_ctx 4096, thinking off, one call at a time)

gemma3:1b, lfm2.5-1.2b, qwen3:1.7b, qwen3.5:2b, granite4.1:3b, ministral-3:3b, llama-3.2-3b,
MamayLM-Gemma-3-4B (Ukrainian-tuned), qwen2.5-coder:7b.

## Measured (`check.py` → `results.md`), no verdict on the text's quality

form errors (a line out of its place), sections /5, dates on the right /3, key facts kept /20, numbers not in
the input (invented), the prompt's placeholders copied, share of Cyrillic, PDF pages, seconds.
Then read by hand: is it a resume one could send after small edits.

## The question

From which size does S give a sendable resume? Does S beat W at the same size (= is it the concept, not the
model)?

## Already learned before the run (gemma3:1b, first prompts)

The model copied the example's year (`| 2001`) into Education and the example's `Розділ 1…` as section names:
an example of form must hold no real-looking value — dates as `РРРР – РРРР` / `YYYY – YYYY`, and in W the
example shows the real section names. Fixed before the measured run.
