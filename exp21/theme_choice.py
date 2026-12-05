"""exp21 — can a small model choose a theme for a wish? A closed list (the 10 themes with their line), the answer
= a name; right when it is one of the fitting ones. python theme_choice.py model ... -> theme_choice.md"""
import os
import re
import sys

from run import HERE, chat
from themes import load

WISHES = [
    ("презентація для першокласників про літні канікули", {"summer", "beach"}),
    ("резюме, щоб виглядало серйозно", {"strict", "paper", "mono-light", "light"}),
    ("доповідь з фізики, показуватиму на проекторі в темному залі", {"dark", "mono-dark", "ocean"}),
    ("урок географії про океани", {"ocean", "beach"}),
    ("офіційний лист директору школи", {"paper", "strict", "light"}),
    ("щось спокійне для уроку літератури", {"soft", "paper"}),
    ("мінімалізм, без кольору", {"mono-light", "mono-dark", "strict"}),
    ("презентація про відпочинок на морі", {"beach", "summer", "ocean"}),
    ("звіт для бухгалтерії", {"strict", "paper", "light", "mono-light"}),
    ("щось тепле і яскраве для дитячого свята", {"summer", "soft"}),
]

PROMPT = """Обери оформлення документа за побажанням людини. Теми:
{themes}

Побажання: {wish}
Відповідай лише назвою однієї теми зі списку, без пояснень.
"""


def main(models):
    themes = load()
    listing = "\n".join(f"{n} — {t['about']}" for n, t in themes.items())
    out = ["# exp21 — a theme chosen for a wish", "", "| model | right /10 | answers |", "|---|---|---|"]
    for m in models:
        right, answers = 0, []
        for wish, ok in WISHES:
            text, s, _ = chat(m, PROMPT.format(themes=listing, wish=wish))
            found = [n for n in themes if re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", text.lower())]
            pick = found[0] if len(found) == 1 else ("?" + text.strip()[:30].replace("|", "/"))
            right += pick in ok
            answers.append(("✓" if pick in ok else "✗") + pick)
        out.append(f"| {m} | {right} | {' '.join(answers)} |")
        print(out[-1], flush=True)
    path = os.path.join(HERE, "theme_choice.md")
    old = open(path, encoding="utf-8").read().splitlines()[4:] if os.path.exists(path) else []
    open(path, "w", encoding="utf-8").write("\n".join(out[:4] + old + out[4:]) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
