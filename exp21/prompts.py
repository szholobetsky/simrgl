"""exp21 — the prompts. Examples of form use placeholders only (AGENTS.md: examples in prompts are abstract).

W (whole) = the resume in one call, as a proc would get it.
S (sections) = the flow: Python writes the name of every section itself; the model writes only the body of
one section per call; Python puts the pieces together.
"""

SECTIONS = {
    "uk": ["Профіль", "Досвід роботи", "Освіта", "Навички", "Мови"],
    "en": ["Profile", "Work experience", "Education", "Skills", "Languages"],
}

RULES = {
    "uk": ("Використовуй лише ці факти: нічого не вигадуй — ні років, ні чисел, ні назв, ні досягнень, "
           "яких немає у фактах; чого немає у фактах — пропусти.\n"
           "Нічого іншого: без таблиць, без ```, без пояснень до чи після."),
    "en": ("Use only these facts: invent nothing — no years, numbers, names or achievements that are not in "
           "the facts; what is not in the facts, leave out.\n"
           "Nothing else: no tables, no ```, no explanations before or after."),
}

WHOLE = {
    "uk": """Напиши резюме за фактами нижче. Строгий діловий стиль, мова — українська.
Розділи, у цьому порядку: {sections}.

Форма (це приклад форми, не змісту; розділ «{s3}» — як приклад списку):
# Ім'я Прізвище
Місто · телефон · пошта

## {s0}
Речення 1. Речення 2.

## {s1}
### Посада 1, Організація 1 | РРРР – РРРР
- що зроблено 1
- що зроблено 2

## {s3}
- пункт 1
- пункт 2

Правила форми: `#` — лише ім'я; `##` — назва розділу; `###` — запис: ліворуч посада й організація \
(або навчальний заклад), після ` | ` — роки; якщо років немає у фактах — рядок без ` | `; \
`- ` — пункт; `**текст**` — жирний.
{rules}

ФАКТИ:
{facts}
""",
    "en": """Write a resume from the facts below. Strict business style, in English.
Sections, in this order: {sections}.

Form (an example of the form, not of the content; "{s3}" as an example of a list):
# First Last
City · phone · email

## {s0}
Sentence 1. Sentence 2.

## {s1}
### Position 1, Organization 1 | РРРР – РРРР
- what was done 1
- what was done 2

## {s3}
- item 1
- item 2

Form rules: `#` — the name only; `##` — a section name; `###` — an entry: on the left the position and \
the organization (or the school), after ` | ` the years; if the facts give no years — the line without ` | `; \
`- ` — an item; `**text**` — bold.
{rules}

FACTS:
{facts}
""",
}

# The flow: one task per call. "head" = the two lines above the sections.
PART = {
    "uk": {
        "head": "З фактів нижче напиши лише шапку резюме — рівно два рядки такої форми:\n"
                "# Ім'я Прізвище\nМісто · телефон · пошта",
        "Профіль": "З фактів нижче напиши лише текст розділу «Профіль» резюме: 2–3 речення — хто ця людина "
                   "і яку роботу шукає. Без заголовка, без списків.",
        "Досвід роботи": "З фактів нижче напиши лише записи розділу «Досвід роботи» резюме, найновіша робота "
                         "перша. Без заголовка розділу. Форма кожного запису (приклад форми, не змісту):\n"
                         "### Посада 1, Організація 1 | YYYY – YYYY\n- що зроблено 1\n- що зроблено 2",
        "Освіта": "З фактів нижче напиши лише записи розділу «Освіта» резюме (навчання, курси). Без заголовка "
                  "розділу. Форма кожного запису (приклад форми, не змісту):\n"
                  "### Спеціальність 1, Навчальний заклад 1 | РРРР\n"
                  "Якщо року немає у фактах — рядок без ` | `.",
        "Навички": "З фактів нижче напиши лише список навичок для резюме, кожна навичка — рядок "
                   "`- навичка`. Без заголовка.",
        "Мови": "З фактів нижче напиши лише список мов для резюме, кожна — рядок `- Мова 1 — рівень`. "
                "Без заголовка.",
    },
    "en": {
        "head": "From the facts below write only the resume's head — exactly two lines of this form:\n"
                "# First Last\nCity · phone · email",
        "Profile": "From the facts below write only the text of the resume's \"Profile\" section: 2–3 sentences "
                   "— who this person is and what job they are looking for. No heading, no lists.",
        "Work experience": "From the facts below write only the entries of the resume's \"Work experience\" "
                           "section, the latest job first. No section heading. The form of each entry (an "
                           "example of the form, not of the content):\n"
                           "### Position 1, Organization 1 | YYYY – YYYY\n- what was done 1\n- what was done 2",
        "Education": "From the facts below write only the entries of the resume's \"Education\" section "
                     "(studies, courses). No section heading. The form of each entry (an example of the form, "
                     "not of the content):\n### Degree 1, School 1 | YYYY\n"
                     "If the facts give no year — the line without ` | `.",
        "Skills": "From the facts below write only the list of skills for the resume, each skill a line "
                  "`- skill`. No heading.",
        "Languages": "From the facts below write only the list of languages for the resume, each a line "
                     "`- Language 1 — level`. No heading.",
    },
}

PART_TAIL = {"uk": "{task}\n{rules}\n\nФАКТИ:\n{facts}\n", "en": "{task}\n{rules}\n\nFACTS:\n{facts}\n"}


def whole_prompt(lang, facts):
    S = SECTIONS[lang]
    return WHOLE[lang].format(sections=", ".join(S), s0=S[0], s1=S[1], s3=S[3], rules=RULES[lang], facts=facts)


def part_prompt(lang, part, facts):
    return PART_TAIL[lang].format(task=PART[lang][part], rules=RULES[lang], facts=facts)
