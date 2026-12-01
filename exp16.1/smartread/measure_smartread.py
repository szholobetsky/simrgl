"""How many gold lines of the AL06 task each smartread mode keeps, per budget."""
import os
import re
import sys
import time

sys.path.insert(0, r"C:\Projects\1bcoder")
import smartread as sr  # noqa: E402

ROOT = os.path.join(os.environ["TEMP"], "exp16_plan", "sqlfluff")
TASK = ("In sqlfluff, the rule AL06 (aliasing.length, src/sqlfluff/rules/aliasing/AL06.py) has no limit "
        "on alias length by default (max_alias_length = None). Plan the change that makes the default "
        "limit 15 characters. Find where the default is set and described, which tests and test fixtures "
        "cover AL06, and what else depends on it (examples in the rule's docstring, the docs, other "
        "rules' fixtures); list every file to change and how to check the change.")
GOLD = {   # file -> regexes of the lines a plan needs from it
    "src/sqlfluff/core/default_config.cfg": [r"^\[sqlfluff:rules:aliasing\.length\]", r"max_alias_length"],
    "src/sqlfluff/rules/aliasing/__init__.py": [r'"max_alias_length"', r"maximum length of an alias"],
    "src/sqlfluff/rules/aliasing/AL06.py": [r"replacement_orders", r"config_keywords", r"groups = \(",
                                            r"self\.max_alias_length"],
    "test/fixtures/rules/std_rule_cases/AL06.yml": [r"test_fail_alias_too_long", r"max_alias_length: 10",
                                                    r"test_pass_no_config"],
    "docsv/configuration/index.md": [r"min_alias_length = 3"],
}
MAGURA = ["src/sqlfluff/core/default_config.cfg", "sqlfluffrs/sqlfluffrs_parser/src/parser/core.rs",
          "src/sqlfluff/core/linter/linted_file.py", "test/fixtures/rules/std_rule_cases/AL10.yml",
          "test/core/config/fluffconfig_test.py", "test/fixtures/rules/std_rule_cases/AL05.yml",
          "docsv/development/versioned-docs-hosting.md", "src/sqlfluff/core/rules/config_info.py",
          "docsv/scripts/assemble-site.py", "test/fixtures/rules/std_rule_cases/AL03.yml"]


def gold_lines(path, lines):
    return {i for i, l in enumerate(lines) for rx in GOLD.get(path, []) if re.search(rx, l)}


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8", errors="replace") as f:
        return f.read().splitlines()


files = list(dict.fromkeys(list(GOLD) + MAGURA))
for budget in (200, 400, 800):
    print(f"\n=== budget {budget} tokens per file")
    print(f"{'mode':8} " + " ".join(f"{os.path.basename(p)[:14]:>14}" for p in GOLD) +
          f" {'gold':>6} {'tok all':>8} {'sec':>6}")
    for mode in sr.MODES:
        hits, tot, used, t0 = [], 0, 0, time.time()
        for p in files:
            lines = read(p)
            chosen = sr.select(lines, TASK, budget, mode)
            used += sum(sr.tokens(lines[i]) for i in chosen)
            if p in GOLD:
                g = gold_lines(p, lines)
                h = len(g & set(chosen))
                hits.append(f"{h}/{len(g)}")
                tot += h
        ngold = sum(len(gold_lines(p, read(p))) for p in GOLD)
        print(f"{mode:8} " + " ".join(f"{h:>14}" for h in hits) +
              f" {tot:>3}/{ngold:<2} {used:>8} {time.time() - t0:>6.1f}")
