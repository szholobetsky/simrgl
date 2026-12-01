"""exp18 — 1bcoder's /flow deepagent_pseudo run straight from the clone (no deploy) on Example's specs,
against an Ollama model: two calls per spec (TREE + READ, then the files in pseudocode), the call check.

  python pseudo_run.py <variant> --model NAME [--host URL] [--plan plan3] [--specs 1.1.1,1.1.2] [--project DIR]
                       [--contract "instruction"]   (the specs contract written first, by the same model)

Every prompt and answer: runs/<variant>/log/NN.md; the files: runs/<variant>/files/.
"""
import importlib.util
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = r"C:\Projects\Example"
FLOW = r"C:\Projects\1bcoder\_bcoder_data\flows\deepagent_pseudo.py"
OPTIONS = {"num_ctx": 8192, "temperature": 0.2, "seed": 1, "num_batch": 256, "num_predict": 3000}


class OllamaChat:
    def __init__(self, host, model, log_dir):
        self.host, self.model, self.log_dir = host.rstrip("/"), model, log_dir
        self.num_ctx, self.params, self.messages = OPTIONS["num_ctx"], {}, []
        # a run that goes on numbers its calls after the ones already logged, never over them
        self.n = len([f for f in os.listdir(log_dir) if f[:2].isdigit() and f.endswith(".md")]) \
            if os.path.isdir(log_dir) else 0

    def _stream_chat(self, msgs):
        body = json.dumps({"model": self.model, "messages": msgs, "stream": False, "think": False,
                           "options": OPTIONS}).encode("utf-8")
        req = urllib.request.Request(self.host + "/api/chat", data=body, headers={"Content-Type": "application/json"})
        t = time.time()
        with urllib.request.urlopen(req, timeout=1800) as r:
            data = json.loads(r.read().decode("utf-8"))
        reply = (data.get("message") or {}).get("content") or ""
        self.n += 1
        secs = time.time() - t
        with open(os.path.join(self.log_dir, f"{self.n:02d}.md"), "w", encoding="utf-8") as f:
            f.write(f"# call {self.n} — {self.model}, {secs:.0f} s, prompt {data.get('prompt_eval_count')} tok, "
                    f"answer {data.get('eval_count')} tok\n\n## system\n{msgs[0]['content']}\n\n"
                    f"## user\n{msgs[-1]['content']}\n\n## answer\n{reply}\n")
        print(f"  [call {self.n}] {secs:.0f} s, prompt {data.get('prompt_eval_count')} tok, "
              f"answer {data.get('eval_count')} tok", flush=True)
        return reply


def main():
    for stream in (sys.stdout, sys.stderr):      # a log file in cp1251 cannot hold every character
        stream.reconfigure(encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    variant = a[0]
    opt = lambda k, d="": a[a.index(k) + 1] if k in a else d
    host, model = opt("--host", "http://localhost:11434"), opt("--model")
    plan, specs, project = opt("--plan", "plan3"), opt("--specs", "1.1.1,1.1.2,1.1.3"), opt("--project")
    run = os.path.join(HERE, "runs", variant)
    log, out = os.path.join(run, "log"), os.path.join(run, "files")
    os.makedirs(log, exist_ok=True)
    spec = importlib.util.spec_from_file_location("deepagent_pseudo_exp18", FLOW)
    dp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dp)
    chat = OllamaChat(host, model, log)
    os.chdir(EXAMPLE)
    t = time.time()
    instruction = opt("--contract")
    if instruction:       # the specs' contract first (deepagent_spec contract, one call), written anew
        dp._ds.run(chat, f'contract {plan} --redo --yes --instruction "{instruction}"')
    for sid in specs.split(","):
        args = f'{plan} --spec {sid} --out "{out}"' + (f' --project "{project}"' if project else "")
        dp.run(chat, args)
    print(f"[exp18] {variant} done in {time.time() - t:.0f} s, {chat.n} call(s)", flush=True)


if __name__ == "__main__":
    main()
