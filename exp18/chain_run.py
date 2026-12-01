"""exp18 — the whole new chain on Example, from 1bcoder's clone (no deploy), against one Ollama model:
  1. /flow deepagent_tree_md "<plan3's task>" --maxdepth 2 --question plan: <plan3's levels>  -> planN
  2. /flow deepagent_clarify propose planN       (proposals only: nobody answers here)
  3. /flow deepagent_spec planN --instruction "..."   (the specs' contract in one call, then the specs)
  4. /flow deepagent_pseudo planN                (the idea cards, a "## spec <id>" section per spec)
  5. /flow deepagent_build planN --test-cmd "python -m pytest -q -p no:cacheprovider" --fix 2

  python chain_run.py <variant> --model NAME [--host URL] [--plan planN] [--instruction "..."] [--from STEP]
--plan planN: go on with that plan (step 1 = deepagent_tree_md resume); every later step skips what is done.
The flows write where they always do (Example/.1bcoder/planMD|spec|pseudo|build/<plan>/); every prompt and
answer: runs/<variant>/log/NN.md.
"""
import importlib.util
import os
import sys
import time

import yaml

import pseudo_run
from pseudo_run import EXAMPLE, HERE, OllamaChat

FLOWS = r"C:\Projects\1bcoder\_bcoder_data\flows"
INSTRUCTION = ("Python 3 and Flask, one SQLite file, no other services; it starts with pip install flask and "
               "python app.py. Tests: pytest with the Flask test client on a temporary SQLite file. A new "
               "project: nothing is written yet.")
TEST_CMD = "python -m pytest -q -p no:cacheprovider"


def load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_chain_exp18", os.path.join(FLOWS, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    variant = a[0]
    opt = lambda k, d="": a[a.index(k) + 1] if k in a else d
    host, model = opt("--host", "http://192.168.0.229:11434"), opt("--model")
    plan, instruction, start = opt("--plan"), opt("--instruction", INSTRUCTION), int(opt("--from", "1"))
    pseudo_run.OPTIONS["num_predict"] = int(opt("--predict", "6000"))
    log = os.path.join(HERE, "runs", variant, "log")
    os.makedirs(log, exist_ok=True)
    chat = OllamaChat(host, model, log)
    os.chdir(EXAMPLE)
    t0 = time.time()

    def step(n, title, fn):
        if n < start:
            return
        t = time.time()
        print(f"\n[exp18] ===== step {n}: {title} =====", flush=True)
        fn()
        print(f"[exp18] step {n} done in {time.time() - t:.0f} s ({chat.n} calls so far)", flush=True)

    tree = load("deepagent_tree_md")
    if plan:
        step(1, f"plan (resume {plan})", lambda: tree.run(chat, f"resume {plan}"))
    else:
        meta = yaml.safe_load(open(os.path.join(EXAMPLE, ".1bcoder", "planMD", "plan3", "_deepagent_meta.yaml"),
                                   encoding="utf-8"))
        levels = ", ".join(meta["plan_labels"])
        step(1, "plan with QUESTIONS",
             lambda: tree.run(chat, f'"{meta["task"]}" --maxdepth {meta.get("maxdepth", 2)} --question plan: {levels}'))
        plan = os.path.basename(load("_agreement").plan_path("last"))
    print(f"[exp18] plan: {plan}", flush=True)
    step(2, "clarify: proposals", lambda: load("deepagent_clarify").run(chat, f"propose {plan}"))
    step(3, "the specs' contract + the specs",
         lambda: load("deepagent_spec").run(chat, f'{plan} --yes --instruction "{instruction}"'))
    step(4, "the idea cards", lambda: load("deepagent_pseudo").run(chat, plan))
    step(5, "code + tests + fix",
         lambda: load("deepagent_build").run(chat, f'{plan} --test-cmd "{TEST_CMD}" --fix 2'))
    print(f"\n[exp18] {variant} ({plan}) done in {time.time() - t0:.0f} s, {chat.n} call(s)", flush=True)


if __name__ == "__main__":
    main()
