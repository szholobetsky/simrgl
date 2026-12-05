"""exp21 sheets — questions about a sales table. Python computes everything.

D (commands): the model turns a person's question into lines of a small closed command list (column / filter /
group / total / sort / top / chart); Python runs them over the table. Then, turn 2: the model writes a 1–2
sentence answer over the result Python computed (only numbers of that table).
P (control): the model writes a Python program (standard library, csv) that prints the answer — the usual
"code interpreter"; run with a timeout, no charts (no plotting library).

python sheets.py [model ...] ; python sheets.py --check -> sheets.md
"""
import csv
import glob
import io
import json
import os
import random
import re
import subprocess
import sys
from collections import defaultdict

from run import HERE, chat, safe

COLS = ["Дата", "Регіон", "Канал", "Товар", "Кількість", "Ціна"]
NUM = {"Кількість", "Ціна"}
DATA_DIR = os.path.join(HERE, "sheets_data")


def make_data():
    rnd = random.Random(21)
    price = {"Чай": 120, "Кава": 250, "Какао": 180, "Цукор": 40}
    rows = []
    for i in range(120):
        ch = rnd.choice(["Магазин", "Магазин", "Інтернет", "Опт"])
        prod = rnd.choice(list(price))
        rows.append({"Дата": f"2026-{rnd.randint(1, 6):02d}-{rnd.randint(1, 28):02d}",
                     "Регіон": rnd.choice(["Київ", "Захід", "Схід", "Південь"]), "Канал": ch, "Товар": prod,
                     "Кількість": rnd.randint(20, 200) if ch == "Опт" else rnd.randint(1, 30),
                     "Ціна": round(price[prod] * rnd.uniform(0.85, 1.15))})
    rows.sort(key=lambda r: r["Дата"])
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, "sales.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(rows)
    return rows


# ---------- the commands: Python's side ----------
def expr_value(expr, row):
    def month(v): return int(str(v)[5:7])
    names = {c: row[c] for c in row}
    src = re.sub(r"month\(\s*(\w+)\s*\)", r"month(__r['\1'])", expr)
    for c in sorted(names, key=len, reverse=True):
        src = re.sub(rf"(?<![\w'])({re.escape(c)})(?![\w'])", f"__r['{c}']", src)
    if re.search(r"[^\w\s\.\+\-\*/\(\)\[\]'_]", src.replace("__r", "")):
        raise ValueError("bad expression")
    return eval(src, {"__builtins__": {}}, {"__r": row, "month": month})


AGG = {"sum": sum, "mean": lambda v: sum(v) / len(v), "count": len, "max": max, "min": min}


def run_commands(text, rows):
    """-> (result rows, columns, chart or None, errors)"""
    rows = [dict(r) for r in rows]; cols = list(COLS); chart = None; errors = []
    for line in re.split(r"[\n;]", text):
        s = line.strip().strip("`").strip()
        if not s or s.lower().startswith(("python", "text", "```")):
            continue
        try:
            m = re.match(r"^column\s+(\w+)\s*=\s*(.+)$", s)
            if m:
                for r in rows: r[m.group(1)] = expr_value(m.group(2), r)
                cols.append(m.group(1)); continue
            m = re.match(r"^filter\s+(\w+)\s*(=|!=|>=|<=|>|<)\s*(.+)$", s)
            if m:
                c, op, v = m.group(1), m.group(2), m.group(3).strip().strip("'\"«»")
                num = lambda x: float(x) if re.match(r"^-?\d+(\.\d+)?$", str(x)) else str(x)
                ops = {"=": lambda a, b: a == b, "!=": lambda a, b: a != b, ">": lambda a, b: a > b,
                       "<": lambda a, b: a < b, ">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b}
                rows = [r for r in rows if ops[op](num(r[c]), num(v))]; continue
            m = re.match(r"^group\s+(\w+)\s+(sum|mean|count|max|min)(?:\s+(\w+))?$", s)
            if m:
                g, a, c = m.groups(); acc = defaultdict(list)
                for r in rows: acc[r[g]].append(r[c] if c else 1)
                name = c or "count"
                rows = [{g: k, name: round(AGG[a](v), 2)} for k, v in acc.items()]; cols = [g, name]; continue
            m = re.match(r"^total\s+(sum|mean|count|max|min)(?:\s+(\w+))?$", s)
            if m:
                a, c = m.groups(); v = [r[c] for r in rows] if c else [1] * len(rows)
                rows = [{"total": round(AGG[a](v), 2)}]; cols = ["total"]; continue
            m = re.match(r"^sort\s+(\w+)(?:\s+(asc|desc))?$", s)
            if m:
                rows.sort(key=lambda r: r[m.group(1)], reverse=m.group(2) == "desc"); continue
            m = re.match(r"^top\s+(\d+)$", s)
            if m:
                rows = rows[:int(m.group(1))]; continue
            m = re.match(r"^chart\s+(bar|line|pie)\s+(\w+)\s+(\w+)$", s)
            if m:
                chart = m.groups(); continue
            errors.append(s)
        except Exception as e:
            errors.append(f"{s}  [{type(e).__name__}: {e}]")
    return rows, cols, chart, errors


# ---------- the questions, with the commands that answer them (gold) ----------
QS = [
    ("Додай колонку Сума — кількість, помножена на ціну. Покажи перші 3 рядки.",
     "column Сума = Кількість * Ціна\ntop 3", None),
    ("Який регіон продав найбільше товарів у штуках?",
     "group Регіон sum Кількість\nsort Кількість desc\ntop 1", None),
    ("Яка середня ціна кожного товару?", "group Товар mean Ціна", None),
    ("Скільки було продажів через інтернет?", "filter Канал = Інтернет\ntotal count", None),
    ("Яка виручка (кількість × ціна) по місяцях?",
     "column Сума = Кількість * Ціна\ncolumn Місяць = month(Дата)\ngroup Місяць sum Сума\nsort Місяць asc", None),
    ("Три найбільші продажі за сумою (кількість × ціна).",
     "column Сума = Кількість * Ціна\nsort Сума desc\ntop 3", None),
    ("Покажи на діаграмі виручку (кількість × ціна) по каналах продажу.",
     "column Сума = Кількість * Ціна\ngroup Канал sum Сума\nchart bar Канал Сума", {"bar", "pie"}),
    ("Яка виручка (кількість × ціна) регіону Захід по кожному товару?",
     "filter Регіон = Захід\ncolumn Сума = Кількість * Ціна\ngroup Товар sum Сума", None),
    ("Яка найбільша кількість в одному продажу в Києві?", "filter Регіон = Київ\ntotal max Кількість", None),
    ("Покажи на лінійній діаграмі продажі в штуках по місяцях.",
     "column Місяць = month(Дата)\ngroup Місяць sum Кількість\nsort Місяць asc\nchart line Місяць Кількість",
     {"line"}),
]

D_PROMPT = """Ти перетворюєш питання людини про таблицю на команди. Python виконає їх і порахує сам — ти нічого не рахуєш.

Таблиця «Продажі», {n} рядків, колонки: Дата (РРРР-ММ-ДД), Регіон, Канал, Товар, Кількість (штук), Ціна (грн за штуку).
Перші рядки:
{head}
Значення колонок: Регіон — {regions}; Канал — {channels}; Товар — {products}.

Команди (по одній у рядку, виконуються зверху вниз; це приклади форми, Колонка1 — будь-яка колонка):
column НоваКолонка = Колонка1 * Колонка2   — додати колонку (+ - * /, числа; month(Колонка1) — місяць дати)
filter Колонка1 = Значення1                — лишити лише ці рядки (= != > < >= <=)
group Колонка1 sum Колонка2                — згрупувати (sum mean count max min); або: group Колонка1 count
total sum Колонка1                         — одне число по всіх рядках (sum mean count max min); або: total count
sort Колонка1 desc                         — упорядкувати (asc або desc)
top N                                      — лишити перші N рядків
chart bar Колонка1 Колонка2                — діаграма (bar, line або pie): підписи, значення

Відповідай лише командами, без пояснень.

Питання: {q}
"""

P_PROMPT = """Напиши програму на Python (лише стандартна бібліотека), яка читає файл sales.csv і друкує відповідь на питання.
Файл: UTF-8, роздільник — кома, перший рядок — назви колонок: Дата (РРРР-ММ-ДД), Регіон, Канал, Товар, Кількість (штук), Ціна (грн за штуку); {n} рядків.
Перші рядки:
{head}
Відповідай лише кодом у блоці ```python.

Питання: {q}
"""

A_PROMPT = """Питання людини: {q}
Python уже порахував результат:
{table}
Напиши відповідь людині 1–2 реченнями. Використовуй лише числа з цього результату, нічого не рахуй сам.
"""


def table_text(rows, cols):
    return "\n".join([" | ".join(cols)] + [" | ".join(str(r.get(c, "")) for c in cols) for r in rows[:12]])


def numbers(text):
    return [float(x.replace(",", ".").replace(" ", "")) for x in re.findall(r"\d[\d ]*(?:[.,]\d+)?", text)
            if x.strip()]


def run(model):
    rows = make_data()
    head = open(os.path.join(DATA_DIR, "sales.csv"), encoding="utf-8").read().splitlines()[:4]
    ctx = dict(n=len(rows), head="\n".join(head), regions="Київ, Захід, Схід, Південь",
               channels="Магазин, Інтернет, Опт", products="Чай, Кава, Какао, Цукор")
    d = os.path.join(HERE, "runs", safe(model)); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "sheets.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else []
    for i, (q, gold, charts) in enumerate(QS):
        if i < len(res):
            continue
        g_rows, g_cols, g_chart, _ = run_commands(gold, rows)
        r = {"q": q}
        text, s, _ = chat(model, D_PROMPT.format(q=q, **ctx))
        m_rows, m_cols, m_chart, errs = run_commands(text, rows)
        r["D"] = {"text": text, "s": s, "errors": errs, "result": table_text(m_rows, m_cols), "chart": m_chart}
        code, s, _ = chat(model, P_PROMPT.format(q=q, **ctx))
        m = re.search(r"```(?:python)?\s*\n(.*?)```", code, re.S)
        src = m.group(1) if m else code
        try:
            out = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", src], cwd=DATA_DIR, capture_output=True,
                                 text=True, timeout=30, encoding="utf-8", errors="replace")
            printed = (out.stdout + ("\nSTDERR: " + out.stderr[-300:] if out.returncode else ""))[:1500]
        except subprocess.TimeoutExpired:
            printed = "TIMEOUT"
        r["P"] = {"text": code, "s": s, "printed": printed}
        if not charts:   # turn 2 over Python's own (gold) result
            gt = table_text(g_rows, g_cols)
            ans, s, _ = chat(model, A_PROMPT.format(q=q, table=gt))
            r["A"] = {"table": gt, "text": ans, "s": s}
        res.append(r)
        json.dump(res, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"{model} q{i + 1}: D {r['D']['s']} s, P {r['P']['s']} s", flush=True)
    write_ods(rows, os.path.join(d, "sheets.ods"))


def score(model_dir):
    rows = make_data(); res = json.load(open(os.path.join(model_dir, "sheets.json"), encoding="utf-8"))
    out = []
    for (q, gold, charts), r in zip(QS, res):
        g_rows, g_cols, g_chart, _ = run_commands(gold, rows)
        key = [str(v) for gr in g_rows for v in gr.values()]
        m_rows, m_cols, m_chart, errs = run_commands(r["D"]["text"], rows)
        mine = {str(v) for mr in m_rows for v in mr.values()}
        bag = lambda rs: sorted(tuple(sorted(str(v) for v in x.values())) for x in rs)
        d_ok = bag(g_rows) == bag(m_rows)          # the same result rows, any order
        if charts:
            d_ok = d_ok and bool(m_chart) and m_chart[0] in charts and m_chart[1:] == g_chart[1:]
            p_ok = None
        else:
            pn = numbers(r["P"]["printed"])
            p_ok = "STDERR" not in r["P"]["printed"] and all(
                (not re.match(r"^-?\d+(\.\d+)?$", k)) and k in r["P"]["printed"] or
                (re.match(r"^-?\d+(\.\d+)?$", k) and any(abs(x - float(k)) <= max(0.01, abs(float(k)) * 0.005)
                                                        for x in pn)) for k in key)
        a = r.get("A")
        a_new = None
        if a:
            tn = numbers(a["table"])
            a_new = [x for x in numbers(a["text"]) if not any(abs(x - t) <= max(0.5, abs(t) * 0.01) for t in tn)]
        out.append({"q": q, "D": d_ok, "D_err": len(errs), "P": p_ok, "A_new": a_new,
                    "A": a["text"].strip() if a else None})
    return out


def check():
    lines = ["# exp21 sheets — measured", "",
             "D = commands run by Python, right result; P = the model's own Python program, right numbers "
             "printed (charts: n/a); A = numbers in the turn-2 answer that are not in Python's result.", ""]
    for md in sorted(glob.glob(os.path.join(HERE, "runs", "*", "sheets.json"))):
        sc = score(os.path.dirname(md)); name = os.path.basename(os.path.dirname(md))
        d = sum(1 for x in sc if x["D"]); p = sum(1 for x in sc if x["P"]); pn = sum(1 for x in sc if x["P"] is not None)
        a_clean = sum(1 for x in sc if x["A_new"] == []); an = sum(1 for x in sc if x["A_new"] is not None)
        lines += [f"## {name}: D {d}/{len(sc)}, P {p}/{pn}, A with no foreign number {a_clean}/{an}", "",
                  "| # | question | D | cmd errors | P | A foreign numbers |", "|---|---|---|---|---|---|"]
        for i, x in enumerate(sc, 1):
            lines.append(f"| {i} | {x['q'][:60]} | {'✓' if x['D'] else '✗'} | {x['D_err']} | "
                         f"{'—' if x['P'] is None else ('✓' if x['P'] else '✗')} | "
                         f"{'—' if x['A_new'] is None else (' '.join(f'{v:g}' for v in x['A_new']) or 'none')} |")
        lines.append("")
    open(os.path.join(HERE, "sheets.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------- .ods: the data with a formula column (LibreOffice computes it) ----------
def write_ods(rows, path):
    from md2odt import NS
    from zipfile import ZipFile, ZipInfo, ZIP_STORED, ZIP_DEFLATED
    from xml.sax.saxutils import escape
    ns = NS + (' xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"'
          ' xmlns:of="urn:oasis:names:tc:opendocument:xmlns:of:1.2"')
    def cell(v):
        if isinstance(v, (int, float)):
            return f'<table:table-cell office:value-type="float" office:value="{v}"><text:p>{v}</text:p></table:table-cell>'
        return f'<table:table-cell office:value-type="string"><text:p>{escape(str(v))}</text:p></table:table-cell>'
    head = "".join(cell(c) for c in COLS + ["Сума"])
    body = []
    for i, r in enumerate(rows, 2):
        body.append("<table:table-row>" + "".join(cell(r[c]) for c in COLS) +
                    f'<table:table-cell table:formula="of:=[.E{i}]*[.F{i}]" office:value-type="float"/>'
                    "</table:table-row>")
    content = (f'<?xml version="1.0" encoding="UTF-8"?><office:document-content {ns}><office:body>'
               f'<office:spreadsheet><table:table table:name="Продажі"><table:table-row>{head}</table:table-row>'
               f'{"".join(body)}</table:table></office:spreadsheet></office:body></office:document-content>')
    manifest = ('<?xml version="1.0" encoding="UTF-8"?><manifest:manifest xmlns:manifest="urn:oasis:names:tc:'
                'opendocument:xmlns:manifest:1.0" manifest:version="1.3"><manifest:file-entry manifest:full-path="/" '
                'manifest:media-type="application/vnd.oasis.opendocument.spreadsheet"/><manifest:file-entry '
                'manifest:full-path="content.xml" manifest:media-type="text/xml"/></manifest:manifest>')
    with ZipFile(path, "w") as z:
        z.writestr(ZipInfo("mimetype"), "application/vnd.oasis.opendocument.spreadsheet", compress_type=ZIP_STORED)
        z.writestr("META-INF/manifest.xml", manifest, compress_type=ZIP_DEFLATED)
        z.writestr("content.xml", content, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif sys.argv[1:] == ["--reexec"]:     # run the saved programs again, no model call
        make_data()
        for path in glob.glob(os.path.join(HERE, "runs", "*", "sheets.json")):
            res = json.load(open(path, encoding="utf-8"))
            for r in res:
                m = re.search(r"```(?:python)?\s*\n(.*?)```", r["P"]["text"], re.S)
                src = m.group(1) if m else r["P"]["text"]
                try:
                    out = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", src], cwd=DATA_DIR,
                                         capture_output=True, text=True, timeout=30, encoding="utf-8",
                                         errors="replace")
                    r["P"]["printed"] = (out.stdout + ("\nSTDERR: " + out.stderr[-300:] if out.returncode
                                                        else ""))[:1500]
                except subprocess.TimeoutExpired:
                    r["P"]["printed"] = "TIMEOUT"
            json.dump(res, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    elif sys.argv[1:] == ["--gold"]:
        rows = make_data()
        for q, gold, _ in QS:
            rr, cc, ch, er = run_commands(gold, rows)
            print(q, "|", er or "", ch or "", "\n", table_text(rr, cc), "\n")
        write_ods(rows, os.path.join(DATA_DIR, "sales.ods"))
    else:
        for m in sys.argv[1:]:
            run(m)
