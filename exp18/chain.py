"""exp18 — from specs to code with a 7B model through general prompts, in N steps.

One vertical slice of Example plan2 (feature 1, "adding stock": specs 1.1.1-1.1.5), the same model
that wrote the specs (qwen2.5-coder:7b, Q4_K_M), Ollama on panteon. Variants:

  direct   the specs -> all the files, one call (the baseline: what a small model does with a spec)
  chain    decisions (once) -> steps of each spec -> Python groups the steps by file ->
           a card per file (its steps + the decisions + the ontology's facts on its words) ->
           each file written from its card alone
  chain_no the same without the ontology's facts

The prompts name no language, framework or kind of system: the task does. Every prompt and
answer is kept in runs/<variant>/log/. The files go to runs/<variant>/app/; check.py measures them.

  python chain.py <variant> [--host URL] [--model NAME] [--words NAME] [--plan P] [--specs a,b] [--tests]
    --tests: after each file, its tests from the same card;
    --model writes the files (and everything when --words is not given); --words writes the steps in
    words: the decisions, the steps, the cards. A variant with "_no" in its name gets no ontology facts.
"""
import json
import os
import re
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = r"C:\Projects\Example"
PLAN = "plan2"
SPECS = ["1.1.1", "1.1.2", "1.1.3", "1.1.4", "1.1.5"]
OPTIONS = {"num_ctx": 8192, "temperature": 0.2, "seed": 1, "num_batch": 256}

P_DIRECT = """Write all the files of this system from the task and the parts of the work below. For
each file: a line FILE: <path from the project folder>, then its complete content in one code block.
Every file complete, nothing left out."""

P_DECIDE = """Before the work is split among people who will not see each other's parts, decide once
everything they must name the same way. From the task and the parts below, write:
- the files of the system, each with what it holds;
- every piece of stored data: its exact name, and the exact names and types of its fields;
- every name one file uses from another: its exact name and its full signature.
Exact names, decided now, one choice each, no alternatives. Plain lines, no code."""

P_STEPS = """Split this one part of the work into small steps. One line per step:
FILE: <a file from the decisions> | <what this step adds to that file, by the decided names>
Only files and names from the decisions; a name that is not there only when nothing decided fits,
marked NEW. Output only the lines."""

P_CARD = """Write the card of ONE file: everything needed to write this file without seeing anything else.
EVERY function, method, class, route or handler in it with its FULL signature: exact name, every
parameter with its type, the return type. No signature may lack a parameter or a type.
What it uses from other files, each with that thing's full signature, written as
<that file's or class's name>.<member>(<arguments>). Its imports.
Under each signature: numbered steps of what it does, every check and every value exact.
Signatures and steps only. No code: not one line of it, nothing written out."""

P_FILE = """Write the complete file {file} from its card below. Only this file, whole, every part
of the card in it. Output the file in one code block."""

P_TEST = """Write the automated tests of the file {file}, from its card below, in the language and the
usual test framework of the task. One test per behaviour the card states, the failures too; each
test checks the exact result the card names. The tests run against the real file, they do not
rewrite it. Output: a line FILE: <path of the test file>, then the test file in one code block."""


def ask(host, model, system, user, n_predict, log_dir, tag):
    """One call; an answer already in the log is read back instead (the same prompt, resumable)."""
    path = os.path.join(log_dir, f"{tag}.md")
    if os.path.isfile(path):
        text = open(path, encoding="utf-8").read()
        logged = re.search(r"^model: (\S+)$", text, re.M)
        if f"## user\n{user}\n\n## answer\n" in text and (not logged or logged.group(1) == model):
            print(f"  {tag}: from the log", flush=True)
            return text.split("\n## answer\n", 1)[1].rstrip("\n")
    # think: false -- granite4.2:3b spent all 1500 tokens thinking and answered "" (1bcoder's runs
    # set /param think false; this script talks to Ollama itself)
    body = {"model": model, "stream": False, "think": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": dict(OPTIONS, num_predict=n_predict)}
    req = urllib.request.Request(f"{host}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())
    out = (d.get("message") or {}).get("content", "")
    sec = time.time() - t
    with open(os.path.join(log_dir, f"{tag}.md"), "w", encoding="utf-8") as f:
        f.write(f"# {tag}  ({sec:.0f} s, prompt {d.get('prompt_eval_count')} t, answer {d.get('eval_count')} t)\n"
                f"model: {model}\n\n"
                f"## system\n{system}\n\n## user\n{user}\n\n## answer\n{out}\n")
    print(f"  {tag}: {sec:.0f} s, prompt {d.get('prompt_eval_count')} t, answer {d.get('eval_count')} t", flush=True)
    return out


def spec_text(sid):
    raw = open(os.path.join(EXAMPLE, ".1bcoder", "spec", PLAN, f"spec_{sid}.md"), encoding="utf-8").read()
    out, skip = [], False
    for line in raw.splitlines():
        s = line.strip()
        if re.match(r"^[A-Z][A-Z _]{2,}:\s*$", s):
            skip = s.split(":")[0] in ("CARDS", "TEST_CARDS", "TDD_TESTS", "SKELETON_FILES", "AGREEMENT")
            if skip:
                continue
        if s.startswith(("SOURCE:", "TESTABILITY:")):
            continue
        if not skip:
            out.append(line)
    return "\n".join(out).strip()


def task_text():
    import yaml
    meta = yaml.safe_load(open(os.path.join(EXAMPLE, ".1bcoder", "planMD", PLAN, "_deepagent_meta.yaml"), encoding="utf-8"))
    return meta["task"].strip()


def files_in(answer):
    """FILE: path, then a code block -> {path: text}."""
    out = {}
    for m in re.finditer(r"FILE:\s*`?([^\s`*]+)`?\**\s*\n+```[^\n]*\n(.*?)\n```", answer, re.S):
        out[m.group(1).strip()] = m.group(2) + "\n"
    return out


def step_lines(answer):
    """[(file, what)] from FILE: <file> | <what> lines; markdown bold and backticks around them do not
    matter (the model wrote **FILE:** database.py | ...: the first parser lost every such line)."""
    out = []
    for line in answer.splitlines():
        s = line.replace("**", "").replace("`", "").strip()
        m = re.match(r"^[-*\d.)\s]*FILE\s*:\s*(\S+)\s*\|\s*(.+)$", s, re.I)
        # a placeholder copied from the prompt (<file>, granite4.2:3b) is not a file
        if m and not re.search(r'[<>:"|?*]', m.group(1)):
            out.append((m.group(1).strip(), m.group(2).strip()))
    return out


def decided_files(decisions):
    """The file names the model itself chose in its decisions (a word with an extension)."""
    names = []
    for m in re.finditer(r"(?<![\w/.-])((?:[\w-]+/)*[\w-]+\.[A-Za-z][A-Za-z0-9]{0,5})(?![\w/-])",
                         decisions.replace("**", "").replace("`", "")):
        n = m.group(1)
        stem, ext = os.path.splitext(os.path.basename(n))
        if n in names or re.match(r"^\d", n) or (len(stem) < 2 and len(ext) < 3):   # e.g, i.e
            continue
        names.append(n)
    # script.js beside static/js/script.js is the same file
    return [n for n in names if not any(o != n and o.endswith("/" + n) for o in names)]


def steps_by_name(answer, files):
    """When the model does not keep the FILE: <file> | <what> form (ministral-3:3b wrote code under
    **app.py** headings, or app.py -> NEW: ...): each paragraph goes to every decided file it names."""
    # a file named as a label starts a new piece: "app.py: ...  templates/index.html: ..." in one
    # paragraph (gemma4:e4b) are two pieces, not one piece of the first file
    names = sorted({x for f in files for x in (f, os.path.basename(f))}, key=len, reverse=True)
    full = {os.path.basename(f): f for f in files}
    label = re.compile(r"(?<![\w/.-])(" + "|".join(re.escape(n) for n in names) + r")(?![\w/-])\s*(?:[:|]|->|→)")
    out = []
    for para in re.split(r"\n\s*\n", answer):
        flat = " ".join(para.replace("**", "").replace("`", "").split())
        marks = list(label.finditer(flat))
        if marks:
            for i, m in enumerate(marks):
                piece = flat[m.end():marks[i + 1].start() if i + 1 < len(marks) else len(flat)].strip()
                if piece:
                    out.append((full.get(m.group(1), m.group(1)), piece[:400]))
            continue
        for f in files:          # no label: the paragraph goes to the first file it names
            if re.search(r"(?<![\w/.-])" + re.escape(f) + r"(?![\w/-])", flat) or \
                    re.search(r"(?<![\w/.-])" + re.escape(os.path.basename(f)) + r"(?![\w/-])", flat):
                out.append((f, flat[:400]))
                break
    return out


# ── the check of the calls between cards (no model; only names and the count of arguments) ──
CHECK_TRIES = 4          # the first card and at most three more
WRONG_CALL = "WRONG CALL: CHECK IT AGAINST THE CARD OF THE CLASS. Write your card again with these calls fixed:"
_SIG = re.compile(r"(?<![\w.])([A-Za-z_]\w*)\s*\(([^()]*)\)")
_REF = re.compile(r"(?<![\w.])([A-Za-z_]\w*)\.([A-Za-z_]\w*)(\s*\(([^()]*)\))?")
_CLASS = re.compile(r"(?i)\bclass\b\W{0,3}([A-Za-z_]\w*)")


def _argc(args):
    parts = [a.strip() for a in args.split(",") if a.strip()]
    return len([a for a in parts if a.split(":")[0].strip() not in ("self", "cls")])


def card_defs(card):
    """{name: set of argument counts} of what a card defines: a name(args) at the start of a line
    (markdown marks and list numbers aside), and the classes it names."""
    defs = {}
    for line in card.splitlines():
        s = re.sub(r"^[\s#>*`\-\d.)]*(?:def |function |func |fun |method |procedure |sub )?", "", line.replace("**", ""))
        m = _SIG.match(s)
        if m:
            defs.setdefault(m.group(1), set()).add(_argc(m.group(2)))
    for m in _CLASS.finditer(card):
        defs.setdefault(m.group(1), set())
    return defs


def _named(member, card):
    """A field, a variable, a decorator: the card names it, without a signature to compare."""
    return bool(re.search(r"(?<![\w])" + re.escape(member) + r"(?![\w])", card))


def _owners(cards):
    """the names a reference may start with -> the card's file: the file's own name and its classes."""
    own = {}
    for path, card in cards.items():
        stem = os.path.splitext(os.path.basename(path))[0]
        own[stem] = path
        for m in _CLASS.finditer(card):
            own[m.group(1)] = path
    return own


def card_refs(path, card, planned):
    """[(target file, member, argument count or None, as written)]: X.member or X.member(args), X the
    name of another planned file or of a class in one."""
    own_stem = os.path.splitext(os.path.basename(path))[0]
    files = {os.path.basename(p) for p in planned.values()}
    out = []
    for m in _REF.finditer(card.replace("**", "").replace("`", "")):
        x, member = m.group(1), m.group(2)
        target = planned.get(x)
        if not target or target == path or x == own_stem or f"{x}.{member}" in files:
            continue                      # database.py is a file's name, not database's member py
        out.append((target, member, _argc(m.group(4)) if m.group(3) else None, m.group(0)))
    return out


def check_card(path, card, cards):
    """-> (wrong calls, the cards they name): only against cards already written."""
    planned = _owners(dict(cards, **{path: card}))
    wrong, named = [], []
    for target, member, argc, raw in card_refs(path, card, planned):
        if target not in cards:
            continue                      # not written yet: the final check looks at it
        defs = card_defs(cards[target])
        if member not in defs and not _named(member, cards[target]):
            wrong.append(f"{raw}: the card of {target} defines no {member}")
        elif member in defs and argc is not None and defs[member] and argc not in defs[member]:
            wrong.append(f"{raw}: the card of {target} has {member} with {sorted(defs[member])} argument(s), "
                         f"the call gives {argc}")
        else:
            continue
        if target not in named:
            named.append(target)
    return wrong, named


def final_check(cards):
    """{card: [what stays broken]} once every card is written."""
    planned = _owners(cards)
    out = {}
    for path, card in cards.items():
        for target, member, argc, raw in card_refs(path, card, planned):
            defs = card_defs(cards.get(target, ""))
            if target not in cards:
                out.setdefault(path, []).append(f"{raw}: no card of {target}")
            elif member not in defs and not _named(member, cards[target]):
                out.setdefault(path, []).append(f"{raw}: {target} defines no {member}")
            elif member in defs and argc is not None and defs[member] and argc not in defs[member]:
                out.setdefault(path, []).append(f"{raw}: {member} takes {sorted(defs[member])}, given {argc}")
    return out


def first_block(answer):
    m = re.search(r"```[^\n]*\n(.*?)\n```", answer, re.S)
    return (m.group(1) if m else answer).rstrip() + "\n"


def onto_facts(words, chars=1500):
    sys.path.insert(0, os.path.join(EXAMPLE, ".1bcoder", "flows"))
    import importlib.util as u
    s = u.spec_from_file_location("ag", os.path.join(EXAMPLE, ".1bcoder", "flows", "_agreement.py"))
    ag = u.module_from_spec(s)
    s.loader.exec_module(ag)
    return ag._ontology_context(os.path.join(EXAMPLE, ".1bcoder", "agreement", PLAN), words, chars)


def write(app_dir, files):
    for path, text in files.items():
        full = os.path.normpath(os.path.join(app_dir, path))
        if not full.startswith(os.path.normpath(app_dir)):
            continue
        os.makedirs(os.path.dirname(full), exist_ok=True)
        open(full, "w", encoding="utf-8").write(text)
        print(f"  -> {path} ({len(text)} chars)")


def main():
    args = sys.argv[1:]
    variant = args[0]
    host = args[args.index("--host") + 1] if "--host" in args else "http://panteon.local:11434"
    model = args[args.index("--model") + 1] if "--model" in args else "qwen2.5-coder:7b"
    # --words: the model of the steps in words (decisions, steps, cards); --model writes the files
    words = args[args.index("--words") + 1] if "--words" in args else model
    tests = "--tests" in args
    check = "--check" in args
    global PLAN, SPECS
    if "--plan" in args:
        PLAN = args[args.index("--plan") + 1]
    if "--specs" in args:
        SPECS = args[args.index("--specs") + 1].split(",")
    run = os.path.join(HERE, "runs", variant)
    log, app = os.path.join(run, "log"), os.path.join(run, "app")
    os.makedirs(log, exist_ok=True)
    os.makedirs(app, exist_ok=True)
    task = task_text()
    parts = "\n\n".join(f"### Part {s}\n{spec_text(s)}" for s in SPECS)
    t0 = time.time()
    print(f"[exp18] {variant} on {host} / words {words}, code {model}", flush=True)
    if variant == "direct":
        ans = ask(host, model, P_DIRECT, f"Task:\n{task}\n\n{parts}", 4000, log, "01_direct")
        write(app, files_in(ans))
    else:
        decisions = ask(host, words, P_DECIDE, f"Task:\n{task}\n\n{parts}", 1500, log, "01_decide")
        steps = {}
        for k, s in enumerate(SPECS, 2):
            ans = ask(host, words, P_STEPS, f"Task:\n{task}\n\nThe decisions:\n{decisions}\n\nThe part {s}:\n{spec_text(s)}",
                      700, log, f"{k:02d}_steps_{s}")
            found = step_lines(ans) or steps_by_name(ans, decided_files(decisions))
            for path, what in found:
                steps.setdefault(path, []).append(f"({s}) {what}")
        with open(os.path.join(run, "steps.json"), "w", encoding="utf-8") as f:
            json.dump(steps, f, indent=1, ensure_ascii=False)
        n = len(SPECS) + 2
        if check:
            # the cards one by one, each one's calls checked against the cards written before it;
            # then the whole set once more; then the files
            cards = {}
            for path, todo in steps.items():
                what = "\n".join(f"- {x}" for x in todo)
                facts = "" if "_no" in variant else onto_facts(what)
                user = (f"Task:\n{task}\n\nThe decisions:\n{decisions}\n\nThe file: {path}\nWhat goes into it:\n{what}"
                        + (f"\n\n{facts}" if facts else ""))
                tag = f"{n:02d}_card_{os.path.basename(path)}"
                card = ask(host, words, P_CARD, user, 2000, log, tag)
                for attempt in range(1, CHECK_TRIES):
                    wrong, named = check_card(path, card, cards)
                    print(f"  {tag}: {len(wrong)} wrong call(s)" + (f": {wrong}" if wrong else ""), flush=True)
                    if not wrong:
                        break
                    shown = "\n\n".join(f"The card of {p}:\n{cards[p]}" for p in named)
                    card = ask(host, words, P_CARD,
                               f"{user}\n\nYour card:\n{card}\n\n{shown}\n\n{WRONG_CALL}\n"
                               + "\n".join(f"- {w}" for w in wrong),
                               2000, log, f"{tag}_retry{attempt}")
                cards[path] = card
                with open(os.path.join(run, f"card_{os.path.basename(path)}.md"), "w", encoding="utf-8") as f:
                    f.write(card)
                n += 2
            broken = final_check(cards)
            with open(os.path.join(run, "broken.json"), "w", encoding="utf-8") as f:
                json.dump(broken, f, indent=1, ensure_ascii=False)
            print(f"  final check: {sum(len(v) for v in broken.values())} broken reference(s): {broken}", flush=True)
            for path, card in cards.items():
                code = ask(host, model, P_FILE.format(file=path), f"The card of {path}:\n{card}", 3000, log,
                           f"{n:02d}_file_{os.path.basename(path)}")
                write(app, {path: first_block(code)})
                n += 1
            print(f"[exp18] {variant} done in {time.time() - t0:.0f} s", flush=True)
            return
        for path, todo in steps.items():
            what = "\n".join(f"- {x}" for x in todo)
            facts = "" if "_no" in variant else onto_facts(what)
            user = (f"Task:\n{task}\n\nThe decisions:\n{decisions}\n\nThe file: {path}\nWhat goes into it:\n{what}"
                    + (f"\n\n{facts}" if facts else ""))
            card = ask(host, words, P_CARD, user, 2000, log, f"{n:02d}_card_{os.path.basename(path)}")
            with open(os.path.join(run, f"card_{os.path.basename(path)}.md"), "w", encoding="utf-8") as f:
                f.write(card)
            code = ask(host, model, P_FILE.format(file=path), f"The card of {path}:\n{card}", 3000, log,
                       f"{n + 1:02d}_file_{os.path.basename(path)}")
            write(app, {path: first_block(code)})
            if tests:
                ans = ask(host, model, P_TEST.format(file=path), f"The card of {path}:\n{card}", 2500, log,
                          f"{n + 1:02d}t_test_{os.path.basename(path)}")
                write(app, files_in(ans))
            n += 2
    print(f"[exp18] {variant} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
