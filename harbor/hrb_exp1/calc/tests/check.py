"""exp15's CHECK and score (exp15/bench/bench_def.py), as a Harbor verifier.

    python3 /tests/check.py <step>      (in the task's folder, /app)

Runs the code the agent left; writes /logs/verifier/reward.json: one 0/1 per point of
exp15 (import, divide, add, sub, mult, expr), `points` (of 6), and `reward`:
  step 1  import             (the indentation fixed: calc imports)
  step 2  divide             (10/2 = 5.0, 5/0 = None)
  step 3  add, sub, mult     (and nothing lost: import and divide still right)
  step 4  points / 6         (= exp15's score; the trial's reward, strategy "final")
Function names as exp15 accepts them (sum / subtract / multiply ...).
"""
import json
import os
import subprocess
import sys

CHECK = r'''
import json, subprocess, sys, os
r = {}
try:
    import calc
    r["import"] = "ok"
except BaseException as e:
    r["import"] = type(e).__name__ + ": " + str(e)[:60]
    print(json.dumps(r)); sys.exit()
NAMES = {"add": ["add", "sum", "plus", "addition"], "sub": ["sub", "subtract", "minus", "subtraction"],
         "mult": ["mult", "multiply", "mul", "times", "product", "multiplication"], "divide": ["divide", "div"]}
def t(f, *a):
    name = next((n for n in NAMES[f] if callable(getattr(calc, n, None))), None)
    if name is None:
        return "ERR missing"
    try:
        return getattr(calc, name)(*a)
    except BaseException as e:
        return "ERR " + type(e).__name__
r["divide"] = [t("divide", 10, 2), t("divide", 5, 0)]
r["add"], r["sub"], r["mult"] = t("add", 2, 3), t("sub", 7, 2), t("mult", 4, 6)
try:
    if not os.path.exists("expr.py"):
        raise FileNotFoundError
    p = subprocess.run([sys.executable, "expr.py"], capture_output=True, text=True, timeout=20)
    r["expr"] = (p.stdout.strip() or p.stderr.strip().splitlines()[-1])[:60] if (p.stdout or p.stderr) else ""
except FileNotFoundError:
    r["expr"] = "missing"
except Exception as e:
    r["expr"] = "ERR " + type(e).__name__
print(json.dumps(r))
'''

WANT = {"import": "ok", "divide": [5.0, None], "add": 5, "sub": 5, "mult": 24, "expr": "1"}
STEP = {1: ["import"], 2: ["divide"], 3: ["import", "divide", "add", "sub", "mult"]}


def score(r):
    ok = {k: r.get(k) == v for k, v in WANT.items()}
    if isinstance(r.get("expr"), str):
        ok["expr"] = r["expr"].strip().split()[-1:] in (["1"], ["1.0"])
    return ok


def main():
    step = int(sys.argv[1])
    workdir = os.environ.get("CALC_DIR", "/app")
    try:
        p = subprocess.run([sys.executable, "-c", CHECK], cwd=workdir, capture_output=True,
                           text=True, timeout=60)
        r = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as e:
        r = {"import": f"check failed: {type(e).__name__}"}
    ok = score(r)
    points = sum(ok.values())
    keys = STEP.get(step)
    reward = round(points / len(ok), 4) if keys is None else float(all(ok[k] for k in keys))
    out = {"reward": reward, "points": points, **{k: int(v) for k, v in ok.items()}}
    logs = os.environ.get("REWARD_DIR", "/logs/verifier")
    os.makedirs(logs, exist_ok=True)
    with open(os.path.join(logs, "reward.json"), "w") as f:
        json.dump(out, f)
    with open(os.path.join(logs, "result.json"), "w") as f:   # what the code gave, for reading
        json.dump(r, f, ensure_ascii=False)
    print(f"step {step}: reward {reward}  points {points}/6  {r}")


if __name__ == "__main__":
    main()
