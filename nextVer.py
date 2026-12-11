#!/usr/bin/env python
"""
nextVer.py <pyproject.toml>

Піднімає останнє число версії в pyproject.toml: 0.1.28 -> 0.1.29.
Конвенція пантеону: у репозиторії стоїть версія НАСТУПНОГО релізу,
тому cicd.py викликає це одразу після build.bat (upload).
Міняє лише рядок `version = "..."` у секції [project]; решту файлу не чіпає.
"""

import re
import sys
from pathlib import Path


def bump(version: str) -> str:
    m = re.fullmatch(r"(.*?)(\d+)", version)
    if not m:
        raise ValueError(f"no trailing number in version {version!r}")
    return f"{m.group(1)}{int(m.group(2)) + 1}"


def main(argv) -> int:
    path = Path(argv[1] if len(argv) > 1 else "pyproject.toml")
    raw = path.read_bytes()
    text = raw.decode("utf-8")

    section = re.search(r"^\[project\][ \t]*\r?$", text, re.MULTILINE)
    if not section:
        print(f"nextVer: no [project] section in {path}")
        return 1
    start = section.end()
    nxt = re.search(r"^\[", text[start:], re.MULTILINE)
    end = start + nxt.start() if nxt else len(text)

    pat = re.compile(r'^(version\s*=\s*")([^"]+)(")', re.MULTILINE)
    m = pat.search(text, start, end)
    if not m:
        print(f"nextVer: no version in [project] of {path}")
        return 1
    old = m.group(2)
    new = bump(old)
    text = text[:m.start(2)] + new + text[m.end(2):]
    path.write_bytes(text.encode("utf-8"))
    print(f"nextVer: {path}: {old} -> {new}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
