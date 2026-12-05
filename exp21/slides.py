"""exp21 slides — a teacher's deck from a textbook passage. W = the deck in one call; O = the outline first
(slide titles only), then each slide in its own call that sees the whole outline (the lesson of the resume:
a part written without the document loses its place).

python slides.py [model ...]  -> runs/<model>/slides_W.*, slides_O.*;  python slides.py --check -> slides.md
"""
import glob
import json
import os
import re
import sys

import md2odp
from run import HERE, PROFILE, chat, safe

TEXT = """Фотосинтез — процес, під час якого зелені рослини на світлі утворюють органічні речовини з вуглекислого газу і води. Він відбувається в хлоропластах — органелах клітин листка, що містять зелений пігмент хлорофіл. Хлорофіл поглинає світлову енергію, переважно червоні й сині промені, а зелені відбиває, тому листя зелене.
Вуглекислий газ надходить у листок через продихи, вода — з ґрунту через корені й судини стебла. У результаті утворюється глюкоза і виділяється кисень. Сумарне рівняння: 6CO2 + 6H2O → C6H12O6 + 6O2 (на світлі, у хлоропластах).
Глюкозу рослина використовує для дихання і росту, частину перетворює на крохмаль про запас. Інтенсивність фотосинтезу залежить від освітлення, температури, вмісту вуглекислого газу в повітрі та забезпечення водою.
Значення фотосинтезу: майже весь кисень атмосфери має фотосинтетичне походження; фотосинтез — джерело органічних речовин для всіх ланцюгів живлення; кам'яне вугілля утворилося з решток рослин, що колись фотосинтезували.
Дослід: рослину дві доби тримають у темряві, потім частину листка закривають фольгою і ставлять рослину на світло. Листок знебарвлюють спиртом і обробляють йодом — синіє лише освітлена частина: там утворився крохмаль."""

KEY = ["хлоропласт", "хлорофіл", "продих", "корен", "глюкоз", "кисен", "6co2", "крохмал", "температур",
       "ланцюг", "йод", "фольг", "червон", "вугілля"]

TASK = "Зроби презентацію до уроку біології в 7 класі на тему «Фотосинтез» за текстом нижче."
RULES = ("Використовуй лише факти з тексту, нічого не додавай. На слайді не більше 5 пунктів, пункт — не більше "
         "12 слів. Нічого іншого: без таблиць, без ```, без пояснень до чи після.")

WHOLE = TASK + """ Титульний слайд і 6–8 слайдів.

Форма (це приклад форми, не змісту):
# Назва презентації
Підзаголовок

## Назва слайда 1
- пункт 1
- пункт 2

## Назва слайда 2
- пункт 1

""" + RULES + "\n\nТЕКСТ:\n{text}\n"

OUTLINE = TASK + """ Спершу лише план: назва презентації, підзаголовок і назви 6–8 слайдів, без їхнього змісту.

Форма (це приклад форми, не змісту):
# Назва презентації
Підзаголовок
## Назва слайда 1
## Назва слайда 2

Нічого іншого: без пунктів, без пояснень.

ТЕКСТ:
{text}
"""

ONE = TASK + """ План презентації вже складено:
{outline}

Напиши лише пункти слайда «{title}» — тільки те, що належить саме цьому слайду, а не іншим слайдам плану.
Без назви слайда. Форма (це приклад форми, не змісту):
- пункт 1
- пункт 2

""" + RULES + "\n\nТЕКСТ:\n{text}\n"


def run(model):
    d = os.path.join(HERE, "runs", safe(model)); os.makedirs(d, exist_ok=True)
    for variant in ("W", "O"):
        path = os.path.join(d, f"slides_{variant}.json")
        if os.path.exists(path):
            continue
        calls = []
        if variant == "W":
            text, s, n = chat(model, WHOLE.format(text=TEXT))
            calls.append({"part": "whole", "text": text, "s": s, "tokens": n}); md = text
        else:
            outline, s, n = chat(model, OUTLINE.format(text=TEXT))
            calls.append({"part": "outline", "text": outline, "s": s, "tokens": n})
            deck, sl = md2odp.slides(outline)
            head = [f"# {deck['title']}"] + ([deck["subtitle"]] if deck["subtitle"] else [])
            plan = "\n".join(head + [f"## {x['title']}" for x in sl])
            pieces = ["\n".join(head)]
            for x in sl:     # Python keeps the order and writes the titles; the model only the items
                body, s, n = chat(model, ONE.format(outline=plan, title=x["title"], text=TEXT))
                calls.append({"part": x["title"], "text": body, "s": s, "tokens": n})
                pieces.append(f"## {x['title']}\n{body.strip()}")
            md = "\n\n".join(pieces) + "\n"
        json.dump({"model": model, "variant": variant, "calls": calls, "md": md},
                  open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        open(path[:-5] + ".md", "w", encoding="utf-8").write(md)
        md2odp.write_odp(md, path[:-5] + ".odp")
        pdf, pages = md2odp.to_pdf(path[:-5] + ".odp", PROFILE)
        print(f"{model} slides {variant}: {sum(c['s'] for c in calls):.0f} s, {md2odp.measure(md)}", flush=True)


def check():
    out = ["# exp21 slides — measured", "",
           "| model | var | title slide | slides | empty | items max | words max | overflow | kept /14 | new numbers | form err | s |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    given = set(re.findall(r"\d+", TEXT))
    for path in sorted(glob.glob(os.path.join(HERE, "runs", "*", "slides_*.json"))):
        r = json.load(open(path, encoding="utf-8")); md = r["md"]; m = md2odp.measure(md)
        low = md.lower().replace("₂", "2")
        kept = sum(1 for k in KEY if k in low)
        new = sorted({x for x in re.findall(r"\d+", md) if x not in given and not re.match(r"^[1-8]$", x)})
        err = sum(1 for l in md.splitlines() if l.strip().startswith(("```", "|", "####")))
        out.append(f"| {r['model'].split('/')[-1][:28]} | {r['variant']} | {'✓' if m['title_slide'] else '✗'} | "
                   f"{m['slides']} | {m['empty']} | {m['items_max']} | {m['words_max']} | "
                   f"{' '.join(map(str, m['overflow'])) or '—'} | {kept} | {' '.join(new) or '—'} | {err} | "
                   f"{round(sum(c['s'] for c in r['calls']))} |")
    open(os.path.join(HERE, "slides.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    else:
        for m in sys.argv[1:]:
            run(m)
