#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CI/CD: генератор .bat для пантеону
----------------------------------
Вікно Tkinter: ліворуч картки проєктів (Build, Git + коміт-повідомлення),
праворуч готовий .bat, який можна поправити руками, скопіювати або зберегти.
Сам нічого не запускає: .bat запускає автор.

Що пише скрипт на кожен відмічений проєкт:
    cd /d "<prefix>\\<project>" || goto :end_<project>
    call build.bat                                   (Build)
    python "<тут>\\nextVer.py" pyproject.toml        (Build: версія +1)
    git add .                                        (Git)
    git commit -m "<повідомлення>" && git push       (Git)
    if errorlevel 1 echo !!! <project>: ... FAILED
    :end_<project>

Лише стандартна бібліотека (tkinter / ttk).
"""

import os
import re
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

HERE = Path(__file__).resolve().parent
NEXTVER = HERE / "nextVer.py"
DEFAULT_PREFIX = r"C:\Projects"

# in the order of their dependencies: a tool goes up to PyPI after the tools
# it requires (simargl needs mokosh and magura, vyrii, alkonost and chur need
# khors, panteon needs all of them)
PROJECTS = [
    "mokosh", "svitovyd", "gamayun", "boyan", "magura", "simargl",
    "yasna", "radogast", "1bcoder", "khors", "chur", "alkonost", "vyrii",
    "syryn", "panteon",
]

_VERSION_RE = re.compile(r'^version\s*=\s*"([^"]+)"', re.MULTILINE)


def read_version(project_dir: Path) -> str:
    """Версія з pyproject.toml проєкту, або '' якщо її не знайдено."""
    try:
        text = (project_dir / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return ""
    m = _VERSION_RE.search(text)
    return m.group(1) if m else ""


def bat_quote(text: str) -> str:
    """Текст усередині "..." у .bat: подвійні лапки -> одинарні, % -> %%."""
    return text.replace('"', "'").replace("%", "%%").replace("\n", " ").strip()


# --------------------
# Картка проєкту
# --------------------
class ProjectCard(ttk.Frame):
    """Один проєкт: головний чекбокс, Build, Git і поле коміт-повідомлення."""

    def __init__(self, parent, name: str):
        super().__init__(parent, relief="groove", borderwidth=1, padding=3)
        self.name = name
        self.version = ""

        self.main_var = tk.BooleanVar(value=False)
        self.build_var = tk.BooleanVar(value=False)
        self.git_var = tk.BooleanVar(value=False)
        self.msg_var = tk.StringVar(value="")

        self.main_cb = ttk.Checkbutton(self, text=name, variable=self.main_var,
                                       command=self._update_state)
        self.main_cb.grid(row=0, column=0, sticky="w")
        self.info_lbl = ttk.Label(self, foreground="gray")
        self.info_lbl.grid(row=0, column=1, sticky="w", padx=6)

        self.build_cb = ttk.Checkbutton(self, text="Build (upload + version +1)",
                                        variable=self.build_var)
        self.build_cb.grid(row=1, column=0, columnspan=2, sticky="w", padx=(20, 0))

        self.git_cb = ttk.Checkbutton(self, text="Git (commit + push)",
                                      variable=self.git_var, command=self._update_state)
        self.git_cb.grid(row=2, column=0, columnspan=2, sticky="w", padx=(20, 0))

        self.msg_entry = ttk.Entry(self, textvariable=self.msg_var)
        self.msg_entry.grid(row=3, column=0, columnspan=2, sticky="we", padx=(40, 2), pady=2)
        self.columnconfigure(1, weight=1)

        self._update_state()

    def refresh(self, prefix: str):
        """Перечитує, чи є проєкт на диску, і його версію."""
        path = Path(prefix) / self.name
        if not path.is_dir():
            self.version = ""
            self.info_lbl.config(text="(not found)")
            self.main_var.set(False)
            self.main_cb.config(state="disabled")
        else:
            self.version = read_version(path)
            self.info_lbl.config(text=self.version or "(no version)")
            self.main_cb.config(state="normal")
        self._update_state()

    def _update_state(self):
        on = self.main_var.get()
        for cb in (self.build_cb, self.git_cb):
            cb.config(state="normal" if on else "disabled")
        if on and self.git_var.get():
            if not self.msg_var.get().strip():
                head = f"{self.name} {self.version}" if self.version else self.name
                self.msg_var.set(f"{head}: ")
            self.msg_entry.grid()
        else:
            self.msg_entry.grid_remove()

    @property
    def active(self) -> bool:
        return self.main_var.get() and (self.build_var.get() or self.git_var.get())


# --------------------
# Головне вікно
# --------------------
class CICDApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("CI/CD Command Generator")
        self.geometry("1000x650")
        self.minsize(800, 500)

        # ---- верхня панель ----
        top = ttk.Frame(self, padding=5)
        top.pack(fill="x")
        ttk.Label(top, text="Projects folder:").pack(side="left")
        self.prefix_var = tk.StringVar(value=DEFAULT_PREFIX)
        prefix_entry = ttk.Entry(top, textvariable=self.prefix_var, width=30)
        prefix_entry.pack(side="left", padx=5)
        prefix_entry.bind("<Return>", lambda e: self.refresh_cards())
        ttk.Button(top, text="Reload", command=self.refresh_cards).pack(side="left")
        ttk.Button(top, text="All", command=lambda: self._select_all(True)).pack(side="left", padx=(15, 0))
        ttk.Button(top, text="None", command=lambda: self._select_all(False)).pack(side="left")
        ttk.Button(top, text="Generate >>>", command=self.generate).pack(side="left", padx=15)
        ttk.Button(top, text="Save .bat...", command=self.save).pack(side="right")
        ttk.Button(top, text="Copy", command=self.copy).pack(side="right", padx=5)

        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=5, pady=(0, 5))

        # ---- ліворуч: картки з прокруткою ----
        left = ttk.Frame(paned)
        paned.add(left, weight=1)
        self.canvas = tk.Canvas(left, highlightthickness=0)
        scroll = ttk.Scrollbar(left, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.card_frame = ttk.Frame(self.canvas)
        self._card_window = self.canvas.create_window((0, 0), window=self.card_frame, anchor="nw")
        self.card_frame.bind("<Configure>",
                             lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>",
                         lambda e: self.canvas.itemconfigure(self._card_window, width=e.width))
        self.canvas.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._on_wheel))
        self.canvas.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))

        self.cards = []
        for name in PROJECTS:
            card = ProjectCard(self.card_frame, name)
            card.pack(fill="x", padx=3, pady=2)
            self.cards.append(card)

        # ---- праворуч: скрипт (можна правити руками) ----
        right = ttk.Frame(paned)
        paned.add(right, weight=2)
        self.output = tk.Text(right, wrap="none", undo=True, font=("Consolas", 10))
        yscroll = ttk.Scrollbar(right, orient="vertical", command=self.output.yview)
        xscroll = ttk.Scrollbar(right, orient="horizontal", command=self.output.xview)
        self.output.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        yscroll.pack(side="right", fill="y")
        xscroll.pack(side="bottom", fill="x")
        self.output.pack(side="left", fill="both", expand=True)

        self._clipboard_keys()
        self.refresh_cards()

    # ---- буфер обміну ----
    # Tk ties Ctrl+V to the letter v: with the Ukrainian layout the key gives
    # Cyrillic_em and nothing is pasted. Read the physical key instead (Windows
    # keycodes = the Latin letters' codes), and add a right-click menu.
    _KEYS = {86: "<<Paste>>", 67: "<<Copy>>", 88: "<<Cut>>"}

    def _clipboard_keys(self):
        for cls in ("TEntry", "Entry", "Text"):
            self.bind_class(cls, "<Control-KeyPress>", self._on_ctrl_key, add="+")
            self.bind_class(cls, "<Button-3>", self._context_menu, add="+")

    def _on_ctrl_key(self, event):
        if event.keysym.lower() in ("v", "c", "x", "a"):
            return None  # the Latin layout: Tk's own bindings do it
        if event.keycode in self._KEYS:
            event.widget.event_generate(self._KEYS[event.keycode])
            return "break"
        if event.keycode == 65:  # A
            self._select_all_text(event.widget)
            return "break"
        return None

    @staticmethod
    def _select_all_text(widget):
        if isinstance(widget, tk.Text):
            widget.tag_add("sel", "1.0", "end-1c")
        else:
            widget.select_range(0, "end")
            widget.icursor("end")

    def _context_menu(self, event):
        w = event.widget
        w.focus_set()
        menu = tk.Menu(self, tearoff=0)
        menu.add_command(label="Cut", command=lambda: w.event_generate("<<Cut>>"))
        menu.add_command(label="Copy", command=lambda: w.event_generate("<<Copy>>"))
        menu.add_command(label="Paste", command=lambda: w.event_generate("<<Paste>>"))
        menu.add_separator()
        menu.add_command(label="Select all", command=lambda: self._select_all_text(w))
        menu.tk_popup(event.x_root, event.y_root)

    # ---- події ----
    def _on_wheel(self, event):
        self.canvas.yview_scroll(int(-event.delta / 120), "units")

    def _select_all(self, on: bool):
        for card in self.cards:
            if str(card.main_cb.cget("state")) != "disabled":
                card.main_var.set(on)
                card._update_state()

    def refresh_cards(self):
        prefix = self.prefix_var.get().strip()
        for card in self.cards:
            card.refresh(prefix)

    # ---- скрипт ----
    def build_script(self) -> str | None:
        prefix = self.prefix_var.get().strip().rstrip("\\/")
        if not prefix:
            messagebox.showerror("Error", "The projects folder is empty.")
            return None

        active = [c for c in self.cards if c.active]
        if not active:
            messagebox.showinfo("Nothing to do", "Tick a project and Build or Git.")
            return None

        no_msg = [c.name for c in active
                  if c.git_var.get() and not c.msg_var.get().strip().rstrip(":").strip()]
        if no_msg:
            messagebox.showerror("Error", "Write a commit message for: " + ", ".join(no_msg))
            return None

        lines = ["@echo off", "setlocal", ""]
        for card in active:
            end, fail = f"end_{card.name}", f"fail_{card.name}"
            lines.append(f"echo === {card.name} ===")
            lines.append(f'cd /d "{prefix}{os.sep}{card.name}" || goto :{end}')
            if card.build_var.get():
                # the steps of build.bat, each checked: a failed build or upload
                # stops this project before nextVer and git
                lines += [
                    "if not exist old mkdir old",
                    r"if exist dist\* move /y dist\* old\ >nul",  # leftovers of a failed run
                    f"python -m build || goto :{fail}",
                    f"twine upload dist/* || goto :{fail}",
                    r"move /y dist\* old\ >nul",
                    f'python "{NEXTVER}" pyproject.toml || goto :{fail}',
                ]
            if card.git_var.get():
                lines.append("git add .")
                lines.append(f'git commit -m "{bat_quote(card.msg_var.get())}" && git push')
                lines.append(f"if errorlevel 1 echo !!! {card.name}: commit or push FAILED")
            if card.build_var.get():
                lines += [
                    f"goto :{end}",
                    f":{fail}",
                    f"echo !!! {card.name}: build, upload or version FAILED"
                    " - the version is not raised, nothing committed",
                ]
            lines.append(f":{end}")
            lines.append("")
        lines.append("pause")
        return "\r\n".join(lines) + "\r\n"

    def generate(self):
        script = self.build_script()
        if script is None:
            return
        self.output.delete("1.0", tk.END)
        self.output.insert(tk.END, script.replace("\r\n", "\n"))

    def _text(self) -> str:
        return self.output.get("1.0", "end-1c")

    def copy(self):
        self.clipboard_clear()
        self.clipboard_append(self._text())

    def save(self):
        text = self._text().strip()
        if not text:
            messagebox.showinfo("Nothing to save", "Generate the script first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".bat", initialfile="cicd.bat",
            filetypes=[("Batch file", "*.bat"), ("All files", "*.*")])
        if path:
            # cmd читає .bat у кодовій сторінці консолі: кирилиця зіпсувалася б
            bad = sorted({ch for ch in text if ord(ch) > 127})
            if bad:
                messagebox.showerror("Error", "Only ASCII in a .bat, found: " + " ".join(bad))
                return
            Path(path).write_bytes((text.replace("\n", "\r\n") + "\r\n").encode("ascii"))


if __name__ == "__main__":
    CICDApp().mainloop()
