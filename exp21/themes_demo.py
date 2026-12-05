"""exp21 — the same content in every theme: the title slide and one content slide of qwen3.5:2b's deck (O), and
the hand-written resume; PNGs in themes_demo/ (LibreOffice renders the first page of a file, so each slide is
its own file). python themes_demo.py [theme ...]"""
import os
import subprocess
import sys

import md2odp
import md2odt
from md2odt import SOFFICE
from themes import load

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "themes_demo")
PROFILE = os.environ.get("LO_PROFILE", os.path.join(HERE, "runs", "_lo"))


def png(path):
    prof = "file:///" + os.path.abspath(PROFILE).replace("\\", "/")
    subprocess.run([SOFFICE, f"-env:UserInstallation={prof}", "--headless", "--convert-to", "png", "--outdir", OUT,
                    path], capture_output=True, timeout=180)


def main(names):
    os.makedirs(OUT, exist_ok=True)
    deck = open(os.path.join(HERE, "runs", "qwen3_5_2b", "slides_O.md"), encoding="utf-8").read()
    parts = deck.split("\n## ")
    title, content = parts[0], "## " + parts[-1]
    resume = open(os.path.join(HERE, "gold", "uk.md"), encoding="utf-8").read()
    for n in names:
        for kind, md, write in (("title", title, md2odp.write_odp), ("slide", content, md2odp.write_odp),
                                ("resume", resume, md2odt.write_odt)):
            path = os.path.join(OUT, f"{n}_{kind}." + ("odt" if kind == "resume" else "odp"))
            write(md, path, n)
            png(path)
        print(n, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(load()))
