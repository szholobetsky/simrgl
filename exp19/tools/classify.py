"""Can a 1-2B model tell, line by line, which kinds of log lines report a problem? One short call per template
(and per value of a few-valued slot), a real example line, YES / NO. Gold by hand."""
import importlib.util, json, os, re, sys, time, requests
spec = importlib.util.spec_from_file_location("keep", "C:/Projects/1bcoder/_bcoder_data/flows/keep.py")
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
os.chdir(os.path.dirname(os.path.abspath(__file__)))

PROMPT = ("A line from the log of a long-running program:\n\n{line}\n\n"
          "Does this line report a problem - an error, a failure, a crash, or work that was skipped or lost? "
          "Answer YES or NO only.")

# the lines that report a problem (by hand); everything else is NO
GOLD_YES = [r"^Traceback", r"^\s*File \"", r"KeyError", r"FileNotFoundError", r"skipped", r"\(39 of 40",
            r"^\s+main\(\)", r"^\s+gold = ", r"^\s+with open"]

def gold(line):
    return any(re.search(g, line) for g in GOLD_YES)

def items():
    seen = set()
    for job in ("B_ok", "C_failed", "D_skipped", "E_stalled"):
        j = F._load(job)
        f, lines = F.facts(j, sample=False)
        for g in f["tpl"]["groups"]:
            ns = {g["a"]}
            for vals in g["v"].values():
                for v, (c, first) in (vals or {}).items():
                    ns.add(first)
            for n in sorted(ns):
                line = lines[n - 1].strip()
                key = F._tpl_text(g) + "|" + " ".join(F._mask(line))
                if key not in seen:
                    seen.add(key)
                    yield job, n, line

def ask(model, line):
    r = requests.post("http://localhost:11434/api/chat", json={"model": model, "stream": False, "think": False,
        "messages": [{"role": "user", "content": PROMPT.format(line=line)}],
        "options": {"num_ctx": 1024, "temperature": 0}}, timeout=600).json()
    return r["message"]["content"].strip(), r.get("prompt_eval_count")

rows = list(items())
print(len(rows), "kinds of lines; problem ones by hand:", sum(gold(l) for _, _, l in rows))
for model in sys.argv[1:]:
    tp = fp = fn = tn = 0
    t0 = time.time()
    for job, n, line in rows:
        a, tok = ask(model, line)
        yes = a.upper().lstrip("*").startswith("YES")
        g = gold(line)
        tp += yes and g; fp += yes and not g; fn += (not yes) and g; tn += (not yes) and not g
        if yes != g:
            print(f"  MISS {model:<12} {job:<10} line {n:<3} gold={'YES' if g else 'NO '} said={a[:20]!r}  {line[:90]}")
    print(f"{model:<14} right {tp + tn}/{len(rows)}  problems found {tp}/{tp + fn}  false alarms {fp}/{fp + tn}  "
          f"{time.time() - t0:.0f} s, ~{tok} tokens a call", flush=True)
