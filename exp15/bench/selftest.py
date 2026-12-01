"""Phase 0 check without a model: CHECK/score on a reference solution and on the
original, run_tree kills a whole tree on timeout, an infra log is marked."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import bench_def as bd

REF_CALC = '''def divide(a, b):
    if b == 0:
        return None
    return a / b


def add(a, b):
    return a + b


def sub(a, b):
    return a - b


def mult(a, b):
    return a * b
'''
REF_EXPR = '''from calc import add, sub, mult
a, b, c = 1, 5, 6
print(sub(mult(b, b), mult(4, mult(a, c))))
'''


def check(files):
    d = tempfile.mkdtemp()
    for name, text in files.items():
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            f.write(text)
    p = subprocess.run([sys.executable, "-c", bd.CHECK], cwd=d, capture_output=True, text=True, timeout=60)
    shutil.rmtree(d)
    return json.loads(p.stdout.strip().splitlines()[-1])


fails = []
r = check({"calc.py": REF_CALC, "expr.py": REF_EXPR})
ok, ok1 = bd.score(r), bd.score(r, one=True)
print("reference      ", sum(ok.values()), "/", len(ok), "| one", sum(ok1.values()), "/", len(ok1), r)
if not all(ok.values()) or not all(ok1.values()):
    fails.append("reference not full marks")

r = check({"calc.py": REF_CALC})
print("no expr.py     ", sum(bd.score(r).values()), r)
if r.get("expr") != "missing" or bd.score(r)["expr"]:
    fails.append("missing expr.py not reported")

r = check({"calc.py": open(bd.ORIGINAL, encoding="utf-8").read()})
print("original       ", sum(bd.score(r).values()), r)
if any(bd.score(r).values()):
    fails.append("original scores")

# timeout kills the whole tree: a shell whose child sleeps
log = open(os.devnull, "w")
t0 = time.time()
cmd = f'"{sys.executable}" -c "import subprocess,sys; subprocess.run([sys.executable, \'-c\', \'import time; time.sleep(60)\'])"'
st = bd.run_tree(cmd, tempfile.gettempdir(), log, timeout=3, shell=True)
time.sleep(1)
left = subprocess.run(["powershell", "-NoProfile", "-Command",
                       "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                       "Where-Object { $_.CommandLine -like '*time.sleep(60)*' } | "
                       "ForEach-Object { $_.ProcessId }"], capture_output=True, text=True).stdout.split()
left = [x for x in left if x.isdigit()]
print("timeout        ", st, f"{time.time() - t0:.1f}s", "orphans:", left)
if st != "timeout" or left:
    fails.append("tree not killed")

with tempfile.NamedTemporaryFile("w", delete=False, suffix=".log", encoding="utf-8") as f:
    f.write("===== task 1\nConnection error.\n")
print("infra          ", bd.status_of("done", f.name))
if bd.status_of("done", f.name) != "infra":
    fails.append("infra not marked")
os.remove(f.name)

print("FAIL: " + "; ".join(fails) if fails else "ALL OK")
