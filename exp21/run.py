"""exp21 — run: every model x language x variant (W whole / S sections); raw answers cached in runs/.

python run.py [model ...]   (default: MODELS). Ollama /api/chat, temperature 0, num_ctx 4096, thinking off.
Then the assembled resume -> .odt -> .pdf (md2odt). One model at a time, one call at a time.
"""
import atexit
import json
import os
import sys
import time
import urllib.request

from cases import RAW
from prompts import SECTIONS, part_prompt, whole_prompt
import md2odt

HOST = os.environ.get("OLLAMA", "http://127.0.0.1:11434")
MODELS = ["gemma3:1b", "LiquidAI/lfm2.5-1.2b-instruct:latest", "qwen3:1.7b", "qwen3.5:2b",
          "granite4.1:3b", "ministral-3:3b", "cas/llama-3.2-3b-instruct:latest",
          "hf.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0-GGUF:Q4_K_M", "qwen2.5-coder:7b-instruct"]
HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE = os.path.join(os.environ.get("LO_PROFILE", os.path.join(HERE, "runs", "_lo")))


_LAST = {"model": None}


def unload(model):
    """Ollama keeps a model in memory 5 min after its last call (up to 3 on a CPU): unload it when the run moves
    on, else several models pile up in RAM (exp21 / exp22 runs were stopped for low memory)."""
    req = urllib.request.Request(HOST + "/api/generate", json.dumps({"model": model, "keep_alive": 0}).encode(),
                                 {"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=60).read()
    except Exception:
        pass


atexit.register(lambda: _LAST["model"] and unload(_LAST["model"]))   # and the last one when the script ends


def chat(model, prompt):
    if _LAST["model"] and _LAST["model"] != model:
        unload(_LAST["model"])
    _LAST["model"] = model
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False, "think": False,
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 1200}}
    for attempt in (0, 1):
        req = urllib.request.Request(HOST + "/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            t = time.time()
            with urllib.request.urlopen(req, timeout=1800) as r:
                out = json.load(r)
            return out["message"]["content"], round(time.time() - t, 1), out.get("eval_count")
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")
            if attempt == 0 and "think" in msg:
                body.pop("think"); continue
            raise RuntimeError(msg)


def safe(model):
    return model.split("/")[-1].replace(":", "_").replace(".", "_")[:40]


def run(model):
    d = os.path.join(HERE, "runs", safe(model)); os.makedirs(d, exist_ok=True)
    for lang in ("uk", "en"):
        facts = RAW[lang]
        for variant in ("W", "S"):
            path = os.path.join(d, f"{lang}_{variant}.json")
            if os.path.exists(path):
                continue
            calls = []
            if variant == "W":
                text, sec, n = chat(model, whole_prompt(lang, facts))
                calls.append({"part": "whole", "text": text, "s": sec, "tokens": n})
                md = text
            else:
                pieces = []
                for part in ["head"] + SECTIONS[lang]:
                    text, sec, n = chat(model, part_prompt(lang, part, facts))
                    calls.append({"part": part, "text": text, "s": sec, "tokens": n})
                    # the flow's own work: Python writes the section name, the model's body goes under it
                    pieces.append(text.strip() if part == "head" else f"## {part}\n{text.strip()}")
                md = "\n\n".join(pieces) + "\n"
            json.dump({"model": model, "lang": lang, "variant": variant, "calls": calls, "md": md},
                      open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            open(path[:-5] + ".md", "w", encoding="utf-8").write(md)
            odt = path[:-5] + ".odt"
            md2odt.write_odt(md, odt)
            pdf, pages = md2odt.to_pdf(odt, PROFILE)
            print(f"{model} {lang} {variant}: {sum(c['s'] for c in calls):.0f} s, pages {pages}", flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:] or MODELS:
        run(m)
