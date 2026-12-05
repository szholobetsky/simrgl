"""exp21 — Q (SQL): the same 10 table questions as sheets.py, but the CSV goes into SQLite and the model writes
one SELECT from the schema Python describes (the author: small local models write SQL well; in sheets.py
qwen3.5:2b wrote SQL on its own where our command list was asked for).

Python: CSV -> sqlite (stdlib), the schema + each column's values / range + 3 rows as the model's "ERD";
the query runs read-only (mode=ro + an authorizer allowing reading only); an error goes back to the model once.
Statistics SQLite lacks are Python functions inside SQL: median(x), stdev(x), corr(x, y).
Right = the result rows equal Python's own (gold) result (numbers to 2 decimals, column names and order ignored);
"lenient" = every gold value is in a result of at most 3x the gold rows.

python sql_eval.py model ...  -> runs/<model>/sql.json ;  python sql_eval.py --check -> sql.md
"""
import csv
import glob
import json
import os
import re
import sqlite3
import statistics
import sys

from run import HERE, chat, safe
from sheets import DATA_DIR, QS, make_data, run_commands

DB = os.path.join(DATA_DIR, "sales.db")
# L = Latin column names (the values stay Ukrainian), a comment says what each means; set by --latin
LATIN = {"Дата": "sale_date", "Регіон": "region", "Канал": "channel", "Товар": "product", "Кількість": "qty", "Ціна": "price"}
MEANING = {"Дата": "дата продажу", "Регіон": "регіон", "Канал": "канал продажу", "Товар": "товар", "Кількість": "кількість, штук", "Ціна": "ціна за штуку, грн"}
MODE = {"latin": False}


def col(n):
    return LATIN[n] if MODE["latin"] else n



class _Agg:
    def __init__(self): self.v = []
    def step(self, *x): self.v.append(x)


class Median(_Agg):
    def finalize(self):
        v = [x[0] for x in self.v if x[0] is not None]; return statistics.median(v) if v else None


class Stdev(_Agg):
    def finalize(self):
        v = [x[0] for x in self.v if x[0] is not None]; return statistics.stdev(v) if len(v) > 1 else None


class Corr(_Agg):
    def finalize(self):
        p = [x for x in self.v if None not in x]
        try: return statistics.correlation([a for a, _ in p], [b for _, b in p])
        except Exception: return None


def build_db():
    make_data()
    if os.path.exists(DB): os.remove(DB)
    con = sqlite3.connect(DB)
    rows = list(csv.DictReader(open(os.path.join(DATA_DIR, "sales.csv"), encoding="utf-8")))
    types = {"Кількість": "INTEGER", "Ціна": "REAL"}
    con.execute("CREATE TABLE sales (" + ", ".join(f"{col(c)} {types.get(c, 'TEXT')}" for c in
                                                   ["Дата", "Регіон", "Канал", "Товар", "Кількість", "Ціна"]) + ")")
    con.executemany("INSERT INTO sales VALUES (?,?,?,?,?,?)",
                    [(r["Дата"], r["Регіон"], r["Канал"], r["Товар"], int(r["Кількість"]), float(r["Ціна"]))
                     for r in rows])
    con.commit(); con.close()


def schema_text():
    """What Python knows about the table, as the model reads it."""
    con = sqlite3.connect(DB)
    n = con.execute("SELECT count(*) FROM sales").fetchone()[0]
    lines = [con.execute("SELECT sql FROM sqlite_master WHERE name='sales'").fetchone()[0] + ";", f"-- {n} rows"]
    for name, typ in [(r[1], r[2]) for r in con.execute("PRAGMA table_info(sales)")]:
        if typ == "TEXT":
            vals = [r[0] for r in con.execute(f'SELECT DISTINCT "{name}" FROM sales ORDER BY 1')]
            note = ("values: " + ", ".join(vals)) if len(vals) <= 12 else f"from {vals[0]} to {vals[-1]}"
        else:
            lo, hi = con.execute(f'SELECT min("{name}"), max("{name}") FROM sales').fetchone()
            note = f"from {lo:g} to {hi:g}"
        uk = next((k for k, v in LATIN.items() if v == name), None) if MODE["latin"] else None
        lines.append(f"-- {name}: " + (f"{MEANING[uk]}; " if uk else "") + note)
    head = con.execute("SELECT * FROM sales LIMIT 3").fetchall()
    con.close()
    return "\n".join(lines + ["-- first rows:"] + [f"-- {r}" for r in head])


def run_sql(sql):
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    con.create_aggregate("median", 1, Median); con.create_aggregate("stdev", 1, Stdev)
    con.create_aggregate("corr", 2, Corr)
    con.set_authorizer(lambda act, *a: sqlite3.SQLITE_OK if act in (
        sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION) else sqlite3.SQLITE_DENY)
    try:
        cur = con.execute(sql)
        return [list(r) for r in cur.fetchmany(200)], [d[0] for d in cur.description or []], None
    except Exception as e:
        return None, None, f"{type(e).__name__}: {e}"
    finally:
        con.close()


PROMPT = """Таблиця SQLite:
{schema}
Діалект SQLite (дати — текст РРРР-ММ-ДД, місяць: strftime('%m', колонка)). Є й функції: median(x), stdev(x), corr(x, y).

Напиши один запит SELECT, що відповідає на питання. Відповідай лише запитом у блоці ```sql.

Питання: {q}
"""
RETRY = "\nТвій запит:\n```sql\n{sql}\n```\nдав помилку: {err}\nНапиши виправлений запит у блоці ```sql.\n"


def extract(text):
    m = re.search(r"```(?:sql)?\s*\n(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip().rstrip(";")


def run(model):
    build_db(); schema = schema_text()
    d = os.path.join(HERE, "runs", safe(model)); os.makedirs(d, exist_ok=True)
    out = []
    for q, _, _ in QS:
        p = PROMPT.format(schema=schema, q=q)
        text, s, _ = chat(model, p)
        sql = extract(text); rows, cols, err = run_sql(sql)
        r = {"q": q, "sql": sql, "s": s, "error": err, "rows": rows, "cols": cols}
        if err:
            text2, s2, _ = chat(model, p + RETRY.format(sql=sql, err=err))
            sql2 = extract(text2); rows2, cols2, err2 = run_sql(sql2)
            r.update(retry_sql=sql2, s=s + s2, retry_error=err2, rows=rows2, cols=cols2)
        out.append(r)
        print(f"{model}: {q[:40]}… {'OK' if r['rows'] is not None else 'ERR'} {r['s']:.0f} s", flush=True)
    json.dump(out, open(os.path.join(d, "sql_latin.json" if MODE["latin"] else "sql.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def norm(v):
    s = str(v).strip()
    if re.match(r"^-?\d+(\.\d+)?$", s): return f"{round(float(s), 2):g}"
    return s


def check():
    data = make_data()
    gold = [run_commands(g, data)[0] for _, g, _ in QS]
    lines = ["# exp21 — Q: SQL over SQLite (same 10 questions as sheets.md)", "",
             "| model | right | lenient | ran (first try) | ran (after one retry) | s |", "|---|---|---|---|---|---|"]
    detail = []
    for path in sorted(glob.glob(os.path.join(HERE, "runs", "*", "sql*.json"))):
        res = json.load(open(path, encoding="utf-8"))
        name = os.path.basename(os.path.dirname(path)) + (" L" if "latin" in path else " U")
        right = len_ = ran1 = ran = 0
        marks = []
        for g, r in zip(gold, res):
            ran1 += r["error"] is None; ran += r["rows"] is not None
            ok = lok = False
            if r["rows"] is not None:
                gb = sorted(tuple(sorted(norm(v) for v in x.values())) for x in g)
                mb = sorted(tuple(sorted(norm(v) for v in x)) for x in r["rows"])
                ok = gb == mb
                got = {norm(v) for x in r["rows"] for v in x}
                lok = ok or (all(norm(v) in got for x in g for v in x.values()) and len(r["rows"]) <= 3 * len(g))
            right += ok; len_ += lok
            marks.append("✓" if ok else ("≈" if lok else "✗"))
            detail.append(f"- {name} {'✓' if ok else ('≈' if lok else '✗')} {r['q'][:50]}: "
                          f"`{(r.get('retry_sql') or r['sql']).replace(chr(10), ' ')[:160]}`"
                          + (f" — {r.get('retry_error') or r['error']}" if r["rows"] is None else ""))
        lines.append(f"| {name} | {right}/10 | {len_}/10 | {ran1}/10 | {ran}/10 | "
                     f"{round(sum(r['s'] for r in res))} |")
    open(os.path.join(HERE, "sql.md"), "w", encoding="utf-8").write("\n".join(lines + ["", "## Queries", ""] + detail) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif sys.argv[1:] == ["--schema"]:
        build_db(); print(schema_text())
    else:
        args = sys.argv[1:]
        if args and args[0] == "--latin":
            MODE["latin"] = True; args = args[1:]
        for m in args:
            run(m)
        MODE["latin"] = False; build_db()
