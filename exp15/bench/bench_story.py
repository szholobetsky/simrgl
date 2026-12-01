"""Prose bench: a story about a cat that ate a meteorite, saved by the agent;
then, in a new session, the cat becomes a dog (no hint about the new name).

    python bench_story.py <model> [--runs N] [--nogate]

--nogate: the same scripts without `/proc gate on action-required-dev` (story_nogate/):
how many saves the gate made, not the model.

Session 1: chat writes the story, /save story_raw.md (a backup), the agent saves story.md.
Session 2a: /read story.md, the writer agent rewrites it (/save_code the whole text).
Session 2b: /read story.md, a plain chat rewrite, /save story_chat.md.
Counts the cat and dog word forms left in each text; the texts stay for reading.
"""
import argparse
import json
import os
import re
import shutil
import sys
import time

import bench_def as bd

HERE = os.path.dirname(os.path.abspath(__file__))
CHAT = r"C:\Projects\1bcoder\chat.py"

# one context for every model: 1bcoder takes the model's maximum otherwise
# (ministral-3:3b: 262144 -> HTTP 500 on the 6 GB P106)
PARAMS = "/ctx 8192\n/param num_ctx 8192\n/param think false\n/param num_predict 3000\n"
S1 = PARAMS + """\
/proc gate on action-required-dev
Write a short story (8-10 sentences) about a cat who ate a piece of a meteorite and became a catorite.
/save story_raw.md
/agent writer save this story to the file story.md
"""
S2_AGENT = PARAMS + """\
/proc gate on action-required-dev
/read story.md
/agent writer in story.md replace the cat with a dog
"""
S2_CHAT = PARAMS + """\
/read story.md
Replace the cat with a dog in this story. Write the whole story.
/save story_chat.md
"""

CAT = r"\b(?:cat\w*|kitt\w*|kitten\w*|feline\w*|meow\w*|purr\w*|whisker\w*|\w*catorite\w*)"
DOG = r"\b(?:dog\w*|pupp\w*|pup\b|canine\w*|hound\w*|bark\w*|woof\w*|\w*dogorite\w*)"


def forms(text):
    low = text.lower()
    return {"cat": sorted(set(re.findall(CAT, low))), "dog": sorted(set(re.findall(DOG, low)))}


def run(d, name, script, model):
    path = os.path.join(d, name + ".txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(script)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", NO_COLOR="1", PYTHONUNBUFFERED="1")
    t0 = time.time()
    logpath = os.path.join(d, name + ".log")
    with open(logpath, "w", encoding="utf-8") as log:
        log.write(f"[bench] host {bd.HOST} model {model}\n")
        log.flush()
        status = bd.run_tree([sys.executable, CHAT, "--scriptapply", path.replace("\\", "/"),
                              "--host", bd.HOST, "--model", model], d, log, env=env, timeout=1800)
    STATUS.append(bd.status_of(status, logpath))
    return int(time.time() - t0)


STATUS = []


def read(p):
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def setup(d):
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(os.path.join(d, ".1bcoder", "agents"))
    os.makedirs(os.path.join(d, ".1bcoder", "proc"))
    shutil.copyfile(os.path.join(HERE, "agents", "writer.txt"), os.path.join(d, ".1bcoder", "agents", "writer.txt"))
    shutil.copyfile(r"C:\Projects\1bcoder\_bcoder_data\proc\action-required.py",
                    os.path.join(d, ".1bcoder", "proc", "action-required-dev.py"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--nogate", action="store_true")
    a = ap.parse_args()
    for n in range(1, a.runs + 1):
        run_story(a.model, n, a.nogate)


def run_story(model, n, nogate=False):
    STATUS.clear()
    gate = "/proc gate on action-required-dev\n"
    s1_script, s2_agent = (S1.replace(gate, ""), S2_AGENT.replace(gate, "")) if nogate else (S1, S2_AGENT)
    base = os.path.join(HERE, "story_nogate" if nogate else "story",
                        model.replace(":", "_").replace("/", "_"), str(n))
    s1 = os.path.join(base, "s1")
    setup(s1)
    out = {"model": model, "run": n, "gate": not nogate, "s1_secs": run(s1, "s1", s1_script, model)}
    story = read(os.path.join(s1, "story.md"))
    out["agent_saved"] = story is not None
    if story is None:
        story = read(os.path.join(s1, "story_raw.md")) or ""
    out["story"] = forms(story)
    for name, script in (("s2_agent", s2_agent), ("s2_chat", S2_CHAT)):
        d = os.path.join(base, name)
        setup(d)
        with open(os.path.join(d, "story.md"), "w", encoding="utf-8") as f:
            f.write(story)
        out[name + "_secs"] = run(d, name, script, model)
        new = read(os.path.join(d, "story_chat.md" if name == "s2_chat" else "story.md"))
        out[name] = forms(new) if new is not None and new != story else "unchanged / not saved"
    bad = [s for s in STATUS if s != "done"]
    out["status"] = bad[0] if bad else "done"
    with open(bd.OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
