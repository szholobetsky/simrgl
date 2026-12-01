"""exp18 — only the last step: the files written again from the cards of a run, by another model.
Nothing before it is asked again: the cards are read from runs/<from>/card_*.md, their files' paths
from runs/<from>/steps.json.

  python code_from_cards.py <from variant> <to variant> --host URL --model NAME
"""
import json
import os
import sys

import chain

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    args = sys.argv[1:]
    src, dst = args[0], args[1]
    host = args[args.index("--host") + 1]
    model = args[args.index("--model") + 1]
    run = os.path.join(HERE, "runs", dst)
    log, app = os.path.join(run, "log"), os.path.join(run, "app")
    os.makedirs(log, exist_ok=True)
    os.makedirs(app, exist_ok=True)
    paths = list(json.load(open(os.path.join(HERE, "runs", src, "steps.json"), encoding="utf-8")))
    print(f"[exp18] files of {src}'s cards by {model} on {host} -> {dst}", flush=True)
    for k, path in enumerate(paths, 1):
        cf = os.path.join(HERE, "runs", src, f"card_{os.path.basename(path)}.md")
        if not os.path.isfile(cf):
            print(f"  no card for {path}", flush=True)
            continue
        card = open(cf, encoding="utf-8").read()
        code = chain.ask(host, model, chain.P_FILE.format(file=path), f"The card of {path}:\n{card}", 3000, log,
                         f"{k:02d}_file_{os.path.basename(path)}")
        chain.write(app, {path: chain.first_block(code)})
    print(f"[exp18] {dst} done", flush=True)


if __name__ == "__main__":
    main()
