"""exp18 — 1bcoder's /flow deepagent_build run straight from the clone (no deploy): the code of each spec
from the idea cards of a deepagent_pseudo run, then its tests, then pytest on them.

  python build_run.py <variant> --model NAME --cards <pseudo variant> [--host URL] [--plan plan3]
                      [--specs 1.1.1,1.1.2] [--test-cmd "python -m pytest -q -p no:cacheprovider"]
                      [--fix N] [--predict 6000] [--redo 1.1.1,1.1.2]   (those specs written again)   (num_predict: 3000 cut ornith:9b's tests off)

Every prompt and answer: runs/<variant>/log/NN.md; the code and tests: runs/<variant>/files/.
"""
import importlib.util
import os
import sys
import time

import pseudo_run
from pseudo_run import EXAMPLE, HERE, OllamaChat

FLOW = r"C:\Projects\1bcoder\_bcoder_data\flows\deepagent_build.py"


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    variant = a[0]
    opt = lambda k, d="": a[a.index(k) + 1] if k in a else d
    host, model, plan = opt("--host", "http://localhost:11434"), opt("--model"), opt("--plan", "plan3")
    specs = opt("--specs", "1.1.1,1.1.2,1.1.3")
    cmd = opt("--test-cmd", "python -m pytest -q -p no:cacheprovider")
    cards = os.path.join(HERE, "runs", opt("--cards"), "files")
    fix = opt("--fix", "0")
    pseudo_run.OPTIONS["num_predict"] = int(opt("--predict", "6000"))
    run = os.path.join(HERE, "runs", variant)
    log, out = os.path.join(run, "log"), os.path.join(run, "files")
    os.makedirs(log, exist_ok=True)
    spec = importlib.util.spec_from_file_location("deepagent_build_exp18", FLOW)
    db = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(db)
    chat = OllamaChat(host, model, log)
    os.chdir(EXAMPLE)
    t = time.time()
    for sid in specs.split(","):
        redo = " --redo" if sid in opt("--redo", "").split(",") else ""
        db.run(chat, f'{plan} --spec {sid} --cards "{cards}" --out "{out}" --test-cmd "{cmd}" --fix {fix}{redo}')
    print(f"[exp18] {variant} done in {time.time() - t:.0f} s, {chat.n} call(s)", flush=True)


if __name__ == "__main__":
    main()
