"""exp18 — what the written files do. Measurement only (it knows this slice is a Python web app on
SQLite; the prompts do not). Per variant: the files, which parse, whether the app imports, its routes,
and a smoke run of "add stock": a POST of an item, then whether a row is stored.

  python check.py <variant> [<variant> ...]
"""
import ast
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

SMOKE = r'''
import importlib, json, os, sqlite3, sys, glob
sys.path.insert(0, os.getcwd())
res = {"import": None, "routes": [], "post": [], "rows": 0}
mods = [m for m in ("app", "main") if os.path.isfile(m + ".py")]
try:
    mod = importlib.import_module(mods[0])
    res["import"] = "ok"
except Exception as e:
    res["import"] = f"{type(e).__name__}: {str(e)[:160]}"
    print(json.dumps(res)); sys.exit(0)
app = next((v for v in vars(mod).values() if type(v).__name__ == "Flask"), None)
if app is None:
    res["import"] = "no Flask app object"; print(json.dumps(res)); sys.exit(0)
for name in ("init_db", "create_tables", "init", "setup_db", "create_db"):
    f = getattr(mod, name, None)
    if callable(f):
        try:
            with app.app_context(): f()
        except Exception as e:
            res["init"] = f"{name}: {type(e).__name__}: {str(e)[:120]}"
        break
res["routes"] = sorted(f"{','.join(sorted(r.methods - {'HEAD','OPTIONS'}))} {r.rule}" for r in app.url_map.iter_rules() if r.endpoint != "static")
c = app.test_client()
item = {"item_name": "rice", "name": "rice", "quantity": "5", "unit": "kg", "low_stock_threshold": "2", "threshold": "2"}
for r in app.url_map.iter_rules():
    if "POST" in r.methods and "<" not in r.rule:
        for how in ("form", "json"):
            try:
                resp = c.post(r.rule, data=item) if how == "form" else c.post(r.rule, json={k: (int(v) if v.isdigit() else v) for k, v in item.items()})
                res["post"].append(f"{r.rule} {how} {resp.status_code}")
            except Exception as e:
                res["post"].append(f"{r.rule} {how} {type(e).__name__}: {str(e)[:100]}")
for db in glob.glob("*.db") + glob.glob("**/*.db", recursive=True) + glob.glob("*.sqlite*"):
    try:
        con = sqlite3.connect(db)
        for (t,) in con.execute("select name from sqlite_master where type='table'"):
            res["rows"] += con.execute(f'select count(*) from "{t}"').fetchone()[0]
    except Exception:
        pass
print(json.dumps(res))
'''


def check(variant):
    app = os.path.join(HERE, "runs", variant, "app")
    files = sorted(os.path.relpath(os.path.join(d, f), app) for d, _s, fs in os.walk(app) for f in fs
                   if "__pycache__" not in d and not f.endswith(".db"))
    py = [f for f in files if f.endswith(".py")]
    parse = {}
    for f in py:
        try:
            ast.parse(open(os.path.join(app, f), encoding="utf-8").read())
            parse[f] = "ok"
        except SyntaxError as e:
            parse[f] = f"line {e.lineno}: {e.msg}"
    for db in [f for f in os.listdir(app) if f.endswith(".db")]:
        os.remove(os.path.join(app, db))
    r = subprocess.run([sys.executable, "-c", SMOKE], cwd=app, capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    try:
        smoke = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        smoke = {"error": (r.stderr or r.stdout)[-300:]}
    tests = None
    if any(os.path.basename(f).startswith("test") for f in py):
        for db in [f for f in os.listdir(app) if f.endswith(".db")]:
            os.remove(os.path.join(app, db))
        t = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", ".",
                            "-o", "pythonpath=."], cwd=app, capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        last = [l for l in t.stdout.strip().splitlines() if l.strip()][-1:] or [t.stderr[-200:]]
        tests = last[0][:200]
    return {"variant": variant, "files": files, "parse": parse, "smoke": smoke, "tests": tests}


if __name__ == "__main__":
    out = [check(v) for v in sys.argv[1:]]
    print(json.dumps(out, indent=1, ensure_ascii=False))
    with open(os.path.join(HERE, "runs", "check.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
