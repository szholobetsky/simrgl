# exp21 — a resume by small local models: one call (W) vs the flow by sections (S)

2026-12-03. Plan and setup: `PLAN.md`. Measures: `check.py` → `results.md`. Raw answers, `.md`, `.odt`, `.pdf`
per model: `runs/<model>/`.

**Interim**: the run was stopped by the system (low memory, 0.6 of 15.7 GB free) after the 1–2B models and
granite4.1:3b uk W. 3B–7B not measured yet.

## So far (1–2B, both languages)

1. **The concept under test lost.** At 1–2B the flow by sections (S) gives *more* form errors than the whole
   resume in one call (W): qwen3.5:2b uk W 0 / S 7, qwen3:1.7b uk W 0 / S 10, en W 0 / S 2–4. Why, from the
   answers: a model writing one section sees all the facts but not the document — it does not know what the
   other sections hold, so it pours every fact into its section (the whole career into "Education", hobbies into
   "Skills"), puts the name in the place of the position (`Оксана Литвиненко | Житомир 2022 – 2023`), and
   "now" becomes a year it guessed (2023). The document's structure is itself the context the model needs —
   the same as exp18 ("files written apart do not link").
2. **W at 2B is close to sendable.** qwen3.5:2b uk W: every section, 20 / 20 facts, no invented number, one
   page. By hand: the ` | ` put between the position and the organization, not before the years; tenses mixed
   ("Збираю…" beside "Вела…"); small embellishments not in the facts ("впроваджую нові методи", "обробка великих
   обсягів даних"); hobbies left out (right). A person fixes it in a minute.
3. **Below 2B nothing usable**: gemma3:1b and lfm2.5-1.2b break the form in either variant; lfm2.5 uk W wrote
   in a Russian-Ukrainian mix and asked a question back.
4. qwen3:1.7b copies the example's placeholders (`Посада 1`, `Організація 1`) even after the fix of the prompts.

## Next

- 3B–7B when memory allows (or on 192.168.0.229, one job at a time).
- The flow is not dead, its unit is wrong: not "a section from all the facts" but "the whole draft in one call,
  then Python measures (form, pages) and asks back about one place" — to measure as variant **W+fix**.

## Slides (qwen3.5:2b only, uk; `slides.py`, `md2odp.py` → `slides.md`)

A 7th-grade biology lesson ("Фотосинтез") from a textbook passage of ~250 words. W = the deck in one call;
O = the outline first (titles only), then each slide in its own call that sees the whole outline.

- **Here the order flips: W failed, O works.** W copied the example's `## Назва слайда 1…6` as titles and pasted
  the passage as paragraphs, cut into six pieces — no items at all. O: 8 slides with real titles, 5 items each,
  13 / 14 key facts, no invented number; the last slide (the experiment) is as a teacher would write it.
- O's faults, all visible to Python: the same facts repeated on slides 1–4 (in spite of "only what belongs to
  this slide"); a title of 52 characters runs into two lines and over the rule; slide 1 ~10 lines (overflow);
  items up to 14 words (limit 12). The model's own: a typo ("Крокмаль"), the experiment's items on the
  "значення" slide too, mild additions that are true but not in the passage ("до певного максимуму").
- Together with the resume: the model needs **the structure written before the content and visible to every
  part**. For a resume the structure is known (the recipe gives it → W with the real section names works); for
  a deck it is not (W has nothing but the placeholder to copy → the outline call must make it first). A part
  written blind (resume S) or a whole with no structure (slides W) both fail at 2B.
- Next for slides: Python measures what it can (title length, lines per slide, words per item, the same item
  on two slides by word overlap) and asks back about one slide at a time — the same W+fix loop as the resume.

## Sheets (qwen3.5:2b only, uk; `sheets.py` → `sheets.md`)

120 sales rows (seeded), 10 questions a marketer asks (a new column, group, filter, top, a chart). Python
computes everything. D = the model turns the question into lines of 7 closed commands, Python runs them;
P (control) = the model writes its own Python program (the usual "code interpreter"); A = turn 2, the model
writes a 1–2 sentence answer over Python's (right) result. LibreOffice opens the `.ods` and computes its formula
column itself (`of:=[.E2]*[.F2]`; the `of` namespace must be declared, else Err:510).

- **At 2B neither works**: D right 2 / 10, P right 1 / 8 (+ the right channel totals on a chart question, where
  P has no chart). D copies the placeholders (`group Колонка1 sum Колонка2`), writes SQL (`select count(*)…`),
  sums text columns; P runs but answers another question (the mean of all prices, not of each product; the
  wrong region; 398 internet sales of 120 rows).
- **Turn 2 is the good part**: over a single number or a short list the answer is right (5 / 8 with no foreign
  number); it fails when it adds up a list itself (`690678`, `217365` — wrong totals it computed) — the "do not
  compute" rule is not kept.
- So for tables the model at 2B can write about numbers, not decide what to compute. Next to try: a closed
  choice per slot (which column to group by — from the list; which measure — sum / mean / count…), the jev way,
  instead of free command lines; and 3B–7B.
- Harness faults found and fixed before these numbers: the programs ran with the console's cp1251 (a crash on
  Cyrillic output, now `-X utf8`); the D score was too lenient (a wrong command that left the table whole passed).

## Themes (`themes.py`, `themes_demo.py` → `themes_demo/_slides.png`, `_resume.png`; `theme_choice.py`)

The author's request: predefined styles a model can apply. A theme = 7 colours + a font: the 8 colour schemes of
vyrii / alkonost (read from `alkonost/ui/themes/*.css` into `themes.json` — a copy, the tools share no library)
+ `strict` (black and white) + `paper` (serif, dark blue). The templates of `md2odt` / `md2odp` hold marks
(`{{BG}} {{TEXT}} {{MUTED}} {{ACCENT}} {{ON}} {{FONT}}`), `themes.paint` fills them. Slides: the page in the
theme's background, the title slide in its accent, an accent bar and rule beside each title, accent dashes.
Documents: the page background, the name and section names in the accent, the dates muted.

- Python checks what it can: every theme's text and accent on its page ≥ 4.5 (WCAG); the colour on the accent
  (title slide) falls back to the most readable of page / text / white / black when the theme's own is not
  (`dark`, `ocean`, `mono-dark` → dark title on a light accent). A slide title longer than ~43 characters is set
  smaller (26 / 22 / 18 pt) to stay on one line (the 52-character title of qwen's deck ran over the rule).
- **Choosing a theme for a wish works even at 1B** (10 wishes, the 10 names with a line each, the answer = a
  name): qwen3.5:2b 10 / 10, gemma3:1b 9 / 10, qwen3:1.7b 7 / 10 (made up `oceania`, `officiale`). A closed
  choice with a describing line is the right size of a decision for these models — unlike the sheets' free
  command lines.
- Not done: pictures; a theme per element (two-column slides, a table style); a person's own template
  (`.otp` / `.ott` made in LibreOffice) read for its styles — the next way to grow the list without code.

## SQL (`sql_eval.py` → `sql.md`; the author: small local models write SQL well)

The same 10 questions; the CSV in SQLite (stdlib); the model reads the schema Python describes (CREATE TABLE,
each column's values or range, 3 rows, "SQLite dialect", the extra functions `median / stdev / corr` — Python
functions registered inside SQL) and writes one SELECT; read-only (`mode=ro` + an authorizer: DELETE and ATTACH
refused); an error goes back to the model once. U = the table's Ukrainian column names, L = Latin names with
the Ukrainian meaning in a comment (values stay Ukrainian). The automatic score is strict (a right query with an
extra column or without LIMIT 1 fails), so **graded by reading**:

| | commands (sheets D) | own Python (sheets P) | SQL U | SQL L |
|---|---|---|---|---|
| qwen3:1.7b | — | — | 5 / 10 | 7 / 10 |
| qwen3.5:2b | 2 / 10 | 1 / 8 | 8 / 10 | 8 / 10 |
| gemma3:1b (v1, no dialect line) | — | — | 1 / 10 | — |

(+ q4 "скільки було продажів" read as units sold by both L runs — my question is ambiguous; not counted.)

- **The author is right**: SQL is the language these models know — 4x our command list at the same 2B. In
  sheets.py qwen3.5:2b had written SQL on its own where the command list was asked for.
- Latin column names remove the "no such column" errors (the models translate `Дата` to `Date`, `Data`):
  all 10 queries ran for both models; it helps the 1.7B more. Without the dialect line qwen3:1.7b wrote MySQL
  (`DATE_FORMAT`). One retry with the error text fixed nothing in any run.
- **The danger is the silent wrong answer, not the error**: SQLite accepts an aggregate without GROUP BY
  (`... ORDER BY SUM(qty*price) LIMIT 3` → one row) and a bare column beside GROUP BY (`GROUP BY Місяць` with
  `Кількість` not summed → one arbitrary row per month), and `' Київ'` with a space → an empty result. All run
  without an error. Python can see these shapes in the query (a bare column in a grouped query, an aggregate in a
  query without GROUP BY that also selects plain columns, an empty result for a filter on a value not in the
  column's list) and say so beside the result — a measured fact, not a verdict.
- Not measured: the researcher's case (a big table, `corr` by group), 3B–20B.
