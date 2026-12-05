"""exp22 — can a small model change one paragraph as asked, and in which form of answer?

W  whole: the model returns the whole new paragraph (as /replace_def returns a whole definition).
P  patch: the model returns OLD: <exact fragment> / NEW: <text> pairs; Python applies them where OLD is found.
N  numbered: Python numbers the sentences [1] [2] …; the model returns only changes — `N: text` (replace),
   `+N: text` (insert after N, +0 = at the start), `-N` (delete); Python applies them.
(FIM is left out: it fills the gap between a prefix and a suffix and takes no request.)

Checked by Python per task: done (the task's own check), kept (the sentences the task should not touch are still
there word for word), applied (the answer could be applied), chatter (text around the answer in W).
python edit.py model ... ; python edit.py --check -> results.md
"""
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp21"))
from run import chat, safe  # noqa: E402
from fuzzy import find  # noqa: E402  (exp21's Ollama call: temperature 0, num_ctx 4096, thinking off)

PARA = {
    "shakespeare": "Вільям Шекспір написав близько 37 п'єс і 154 сонети. Найпопулярнішою сьогодні залишається "
                   "трагедія «Гамлет», яку ставлять у театрах по всьому світу. «Ромео і Джульєтту» часто переносять "
                   "у сучасні декорації, а «Макбета» екранізували понад десять разів. Мова Шекспіра здається "
                   "складною, тому школи обирають сучасні переклади. В Україні його читають, зокрема, у перекладах "
                   "Юрія Андруховича. Глядачів приваблює те, що його герої вагаються, заздрять і кохають так само, "
                   "як люди сьогодні.",
    "leaves": "Хлорофіл поглинає червоне і синє світло, а зелене відбиває, тому листя здаеться зеленим. Восени "
              "хлорофіл руйнуеться, і стають помітними жовті та оранжеві пігменти. Ці пігменти були в листі ввесь "
              "час, але їх приховував хлорофіл. Червоний колір деяких листків дають антоціани, які утворюються "
              "саме восени.",
    "email": "Шановні колеги, нагадуємо, що звіт за третій квартал треба подати до 15 жовтня. Таблицю з витратами "
             "надсилайте Олені Кравчук, а пояснювальну записку — у спільну папку. Якщо дані ще не готові, "
             "попередьте нас заздалегідь, бо зведений звіт іде до дирекції 20 жовтня. Дякуємо за швидку роботу "
             "минулого кварталу.",
}


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def has(t, *w): return all(x.lower() in t.lower() for x in w)
def hasnt(t, *w): return not any(x.lower() in t.lower() for x in w)


# (paragraph, request, sentences the request may touch (0-based; None = any), check(new text) -> bool)
TASKS = [
    ("shakespeare", "Додай після речення про «Гамлета» нове речення: його вперше поставили близько 1600 року.",
     set(), lambda t: has(t, "1600") and len(sentences(t)) == 7),
    ("shakespeare", "Прибери згадку про екранізації «Макбета», а про «Ромео і Джульєтту» залиш.",
     {2}, lambda t: hasnt(t, "екраніз", "Макбет") and has(t, "Ромео")),
    ("shakespeare", "Виправ: у Шекспіра не 37, а 38 п'єс.", {0}, lambda t: has(t, "38") and hasnt(t, "37 ")),
    ("shakespeare", "Скороти абзац до трьох речень, «Гамлет» залиш.", None,
     lambda t: len(sentences(t)) <= 3 and has(t, "Гамлет")),
    ("shakespeare", "Зроби останнє речення простішим, для школярів.", {5}, lambda t: len(sentences(t)) >= 6),
    ("leaves", "Виправ одруківки.", {0, 1}, lambda t: has(t, "здається", "руйнується") and hasnt(t, "здаеться", "руйнуеться")),
    ("leaves", "Заміни слово «пігменти» на «барвники» всюди.", {1, 2},
     lambda t: hasnt(t, "пігмент") and t.lower().count("барвник") >= 2),
    ("leaves", "Додай на самий початок речення: «Чому восени листя жовтіє?»", set(),
     lambda t: t.strip().startswith("Чому восени листя жовтіє?")),
    ("leaves", "Перетвори абзац на список із чотирьох пунктів.", None,
     lambda t: len([l for l in t.splitlines() if re.match(r"^\s*[-*•]\s+|^\s*\d+[.)]\s+", l)]) == 4),
    ("email", "Перенеси термін подачі з 15 на 17 жовтня.", {0}, lambda t: has(t, "17 жовтня", "20 жовтня") and hasnt(t, "15 жовтня")),
    ("email", "Прибери подяку в кінці.", {3}, lambda t: hasnt(t, "Дякуємо") and len(sentences(t)) == 3),
    ("email", "Додай, що з питаннями можна дзвонити Олені Кравчук: 044 123 45 67.", set(),
     lambda t: has(t, "044 123 45 67")),
    ("email", "Зроби лист менш офіційним, по-дружньому.", None, lambda t: has(t, "17") or has(t, "15")),
]

W = """Ось абзац:
{para}

Прохання: {req}
Напиши лише новий абзац цілком. Нічого не пояснюй.
"""

P = """Ось абзац:
{para}

Прохання: {req}
Відповідай лише заміною такої форми (це приклад форми, не змісту):
OLD: точний фрагмент 1 з абзацу
NEW: новий текст 1
Якщо замін кілька — кожна з нового рядка OLD:. Щоб додати текст, візьми в OLD сусіднє речення, а в NEW повтори його разом із новим. Щоб видалити — NEW: порожній. Нічого не пояснюй.
"""

N = """Ось абзац, речення пронумеровано:
{numbered}

Прохання: {req}
Відповідай лише змінами, по одній у рядку (це приклади форми, не змісту):
N: новий текст речення N   — замінити речення N
+N: текст нового речення   — додати речення після речення N (+0 — на самий початок)
-N                         — видалити речення N
Нічого не пояснюй.
"""


def apply_patch(para, ans, fuzzy=False):
    pairs = re.findall(r"OLD:\s*(.*?)\s*\nNEW:\s*(.*?)(?=\nOLD:|\Z)", ans.strip().strip("`") + "\n", re.S)
    if not pairs:
        return None, "no OLD/NEW"
    t = para
    for old, new in pairs:
        old, new = old.strip(), new.strip()
        if old and old in t:
            t = t.replace(old, new, 1); continue
        hit = find(t, old) if (fuzzy and old) else None
        if not hit:
            return None, f"OLD not found: {old[:50]}"
        t = t[:hit["start"]] + new + t[hit["end"]:]
    return re.sub(r"\s{2,}", " ", t).strip(), None


def apply_numbered(para, ans):
    s = sentences(para)
    repl, ins, dele, n_ops = {}, {}, set(), 0
    for line in ans.strip().strip("`").splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^\[?(\+|-)?(\d+)\]?\s*(?::\s*(.*))?$", line) or             re.match(r"^\[()(\d+)\]\s+(.+)$", line)      # "[k] text" = the whole sentence k, as numbered
        if not m:
            return None, f"bad line: {line[:50]}"
        sign, k, text = m.group(1), int(m.group(2)), (m.group(3) or "").strip()
        n_ops += 1
        if sign == "-":
            dele.add(k)
        elif sign == "+":
            ins.setdefault(k, []).append(text)
        else:
            if not 1 <= k <= len(s) or not text:
                return None, f"bad number or empty: {line[:50]}"
            repl[k] = text
    if not n_ops:
        return None, "no changes"
    out = ins.get(0, [])
    for i, x in enumerate(s, 1):
        if i not in dele:
            out.append(repl.get(i, x))
        out += ins.get(i, [])
    return " ".join(out), None


def run(model):
    d = os.path.join(HERE, "runs", safe(model)); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "edit.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    for i, (pk, req, _, _) in enumerate(TASKS):
        para = PARA[pk]
        numbered = "\n".join(f"[{j}] {x}" for j, x in enumerate(sentences(para), 1))
        for form, tpl in (("W", W), ("P", P), ("N", N)):
            key = f"{i}{form}"
            if key in res:
                continue
            ans, s, _ = chat(model, tpl.format(para=para, req=req, numbered=numbered))
            res[key] = {"answer": ans, "s": s}
            json.dump(res, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"{model} task {i + 1}/{len(TASKS)}", flush=True)


CHATTER = re.compile(r"^(ось|звісно|новий абзац|оновлений|виправлений|here|абзац:)", re.I)


def score(path):
    res = json.load(open(path, encoding="utf-8"))
    rows = []
    for i, (pk, req, touch, check) in enumerate(TASKS):
        para = PARA[pk]; orig = sentences(para)
        row = {"task": i + 1, "req": req}
        for form in "WPFN":
            r = res.get(f"{i}{'P' if form == 'F' else form}")
            if not r:
                continue
            ans = r["answer"]
            if form == "W":
                t, err = ans.strip().strip("`").strip(), None
                chatter = bool(CHATTER.match(t)) or "\n\n" in t and len(sentences(t.split("\n\n")[0])) < 2
            elif form in "PF":
                (t, err), chatter = apply_patch(para, ans, fuzzy=form == "F"), False
            else:
                (t, err), chatter = apply_numbered(para, ans), False
            if t is None:
                row[form] = {"applied": False, "done": False, "kept": None, "err": err}
                continue
            keep = [x for j, x in enumerate(orig) if touch is not None and j not in touch]
            kept = None if touch is None else (sum(1 for x in keep if x in t) / len(keep) if keep else 1.0)
            row[form] = {"applied": True, "done": bool(check(t)), "kept": kept, "chatter": chatter, "text": t}
        rows.append(row)
    return rows


def check():
    out = ["# exp22 — one paragraph changed as asked: W whole / P patch / N numbered sentences", "",
           "done = the task's own check; ok = done and every sentence it should not touch kept word for word "
           "(and, for W, no text around); applied = the answer could be applied.", "",
           "F = the same P answers, OLD found by letters from both ends (fuzzy.py).", "",
           "| model | W ok | W done | W kept | P applied | P ok | F applied | F ok | N applied | N ok | s |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    detail = []
    for path in sorted(glob.glob(os.path.join(HERE, "runs", "*", "edit.json"))):
        name = os.path.basename(os.path.dirname(path)); rows = score(path)
        secs = round(sum(v["s"] for v in json.load(open(path, encoding="utf-8")).values()))
        def ok(f, r):
            x = r.get(f)
            return bool(x and x["applied"] and x["done"] and (x["kept"] in (None, 1.0)) and not x.get("chatter"))
        n = len(rows)
        kept = [r["W"]["kept"] for r in rows if r.get("W") and r["W"]["kept"] is not None]
        out.append(f"| {name} | {sum(ok('W', r) for r in rows)}/{n} | {sum(1 for r in rows if r.get('W') and r['W']['done'])}/{n} | "
                   f"{sum(kept) / len(kept):.2f} | {sum(1 for r in rows if r.get('P') and r['P']['applied'])}/{n} | "
                   f"{sum(ok('P', r) for r in rows)}/{n} | {sum(1 for r in rows if r.get('F') and r['F']['applied'])}/{n} | "
                   f"{sum(ok('F', r) for r in rows)}/{n} | {sum(1 for r in rows if r.get('N') and r['N']['applied'])}/{n} | "
                   f"{sum(ok('N', r) for r in rows)}/{n} | {secs} |")
        detail.append(f"\n## {name}\n")
        for r in rows:
            marks = " ".join(f"{f}:{'✓' if ok(f, r) else ('✗' + (r[f].get('err') or ('kept ' + format(r[f]['kept'], '.2f') if r[f]['kept'] not in (None, 1.0) else ('chatter' if r[f].get('chatter') else 'not done'))) if r.get(f) else '?')}" for f in "WPFN")
            detail.append(f"- {r['task']}. {r['req'][:60]} — {marks}")
    open(os.path.join(HERE, "results.md"), "w", encoding="utf-8").write("\n".join(out + detail) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    else:
        for m in sys.argv[1:]:
            run(m)
