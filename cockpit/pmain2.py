#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
CI/CD командний генератор
-------------------------
Графічний інтерфейс, що дозволяє:

* вибирати проєкти та операції (build / git)
* задавати базовий шлях до проєктів
* вводити коміт-повідомлення (показується лише при виборі git)
* генерувати «скрипт» у вигляді одного текстового блоку
* переглядати його у правій панелі

Використовує лише стандартну бібліотеку Tkinter (з модулем ttk).
"""

import tkinter as tk
from tkinter import ttk
from pathlib import Path
import os

# --------------------
# Константи
# --------------------
PROJECTS = [
    "1bcoder", "simargl", "svitovyd", "gamayun", "syryn",
    "vyrii", "khors", "alkonost", "radogast", "yasna",
    "boyan", "magura", "panteon"
]

# --------------------
# Віджет «Картка проєкту»
# --------------------
class ProjectCard(tk.Frame):
    """Картка одного проєкту з чекбоксами та полем для commit-повідомлення."""

    def __init__(self, parent, name, *args, **kwargs):
        super().__init__(parent, *args, **kwargs)
        self.project_name = name

        # Перемінні стану
        self.main_var  = tk.BooleanVar(value=True)
        self.build_var = tk.BooleanVar(value=False)
        self.git_var   = tk.BooleanVar(value=False)
        self.commit_msg_var = tk.StringVar(value="")

        # --- Основний чекбокс (ім’я проєкту) ---
        self.main_cb = ttk.Checkbutton(
            self,
            text=name,
            variable=self.main_var,
            command=self._update_state
        )
        self.main_cb.grid(row=0, column=0, sticky="w", padx=5, pady=2)

        # --- Суб-чекбокси ---
        self.build_cb = ttk.Checkbutton(
            self,
            text="Build",
            variable=self.build_var
        )
        self.build_cb.grid(row=1, column=0, sticky="w", padx=20)

        self.git_cb = ttk.Checkbutton(
            self,
            text="Git",
            variable=self.git_var,
            command=self._toggle_git
        )
        self.git_cb.grid(row=2, column=0, sticky="w", padx=20)

        # --- Поле для commit-повідомлення ---
        self.commit_lbl = ttk.Label(self, text="Commit:")
        self.commit_entry = ttk.Entry(
            self,
            textvariable=self.commit_msg_var,
            width=20
        )

        # Позиціонування commit-поля
        self.commit_lbl.grid(row=3, column=0, sticky="w", padx=40, pady=2)
        self.commit_entry.grid(row=3, column=1, sticky="w", padx=2)

        # Показувати/ховати commit-поля
        self.commit_lbl.grid_remove()
        self.commit_entry.grid_remove()

        # Додаємо рамку для краси
        self.config(relief="groove", borderwidth=1, padx=2, pady=2)

    # --------------------
    # Методи підтримки стану
    # --------------------
    def _update_state(self):
        """Увімкнення/вимкнення підчекбоксу при виборі основного чекбоксу."""
        state = "normal" if self.main_var.get() else "disabled"
        self.build_cb.config(state=state)
        self.git_cb.config(state=state)

        if not self.main_var.get():
            self.git_var.set(False)
            self.commit_lbl.grid_remove()
            self.commit_entry.grid_remove()

    def _toggle_git(self):
        """Показ/хвіст поля для commit-повідомлення при виборі git-чекбоксу."""
        if self.git_var.get() and self.main_var.get():
            self.commit_lbl.grid()
            self.commit_entry.grid()
        else:
            self.commit_lbl.grid_remove()
            self.commit_entry.grid_remove()

# --------------------
# Головний додаток
# --------------------
class CICDApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("CI/CD Command Generator")
        self.geometry("900x600")
        self.minsize(800, 500)

        # ---- Верхня панель (prefix + кнопка) ----
        top_frame = ttk.Frame(self)
        top_frame.pack(fill="x", padx=5, pady=5)

        ttk.Label(top_frame, text="Base Path / Prefix:").pack(side="left")
        self.prefix_var = tk.StringVar(value=r"C:\Project")
        self.prefix_entry = ttk.Entry(top_frame, textvariable=self.prefix_var, width=30)
        self.prefix_entry.pack(side="left", padx=5)

        self.gen_btn = ttk.Button(top_frame, text="[ >>> ]", command=self.generate_commands)
        self.gen_btn.pack(side="left", padx=5)

        # ---- PanedWindow (ліва + права панель) ----
        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=5, pady=5)

        # ----- Ліва панель (Project Cards) -----
        left_container = ttk.Frame(paned)
        paned.add(left_container, weight=1)

        # Create a Scrollable Frame for the cards
        scrollable_frame = tk.Frame(left_container)
        scrollable_frame.pack(fill="both", expand=True)

        # Create a Canvas inside the scrollable frame
        self.canvas = tk.Canvas(scrollable_frame)
        self.canvas.pack(fill="both", expand=True)

        # Create a Scrollbar for the Canvas
        scrollbar = ttk.Scrollbar(
            scrollable_frame,
            orient="vertical",
            command=self.canvas.yview
        )
        scrollbar.pack(side="right", fill="y")

        # Configure the Canvas to use the scrollbar
        self.canvas.configure(yscrollcommand=scrollbar.set)

        # Create a frame inside the Canvas to hold the cards
        self.card_frame = ttk.Frame(self.canvas)
        self.canvas.create_window((0, 0), window=self.card_frame, anchor="nw")

        # Bind the scroll events to update the Canvas view
        self.card_frame.bind("<Configure>", self._on_card_frame_configure)

        # Створення карток
        self.cards = []
        for name in PROJECTS:
            card = ProjectCard(self.card_frame, name)
            card.pack(fill="x", padx=5, pady=2)
            self.cards.append(card)

        # ----- Права панель (Command Output) -----
        right_container = ttk.Frame(paned)
        paned.add(right_container, weight=3)

        # Текстове поле з вертикальним скролом
        self.output_text = tk.Text(
            right_container,
            wrap="none",
            height=20,
            state="disabled"
        )
        self.output_text.pack(side="left", fill="both", expand=True)

        right_scroll = ttk.Scrollbar(
            right_container,
            orient="vertical",
            command=self.output_text.yview
        )
        right_scroll.pack(side="right", fill="y")
        self.output_text.configure(yscrollcommand=right_scroll.set)

    # --------------------
    # Події
    # --------------------
    def _on_card_frame_configure(self, event):
        """Налаштовує scrollregion Canvas після зміни розміру Frame."""
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def generate_commands(self):
        """Генерує скрипт команд і відображає його у правому полі."""
        prefix = self.prefix_var.get().strip()
        if not prefix:
            tk.messagebox.showerror("Error", "Prefix path cannot be empty.")
            return

        # Забезпечимо, що в кінець шляху додаємо роздільник
        if not prefix.endswith((os.sep, '/')):
            prefix += os.sep

        lines = []

        for card in self.cards:
            if not card.main_var.get():
                continue  # пропускаємо неактивні проєкти

            proj_path = f"{prefix}{card.project_name}"
            lines.append(f"cd {proj_path}")

            if card.build_var.get():
                lines.append("call build.bat")
                lines.append("python nextVer.py pyproject.toml")

            if card.git_var.get():
                commit_msg = card.commit_msg_var.get() or "No commit message"
                lines.append("git add .")
                # Для лапок в повідомленні додаємо escape
                escaped_msg = commit_msg.replace('"', r'\"')
                lines.append(f'git commit -m "{escaped_msg}"')
                lines.append("git push")

            lines.append("")  # Порожній рядок між проєктами

        lines.append("pause")

        # Вставляємо в текстове поле
        self.output_text.config(state="normal")
        self.output_text.delete("1.0", tk.END)
        self.output_text.insert(tk.END, "\n".join(lines))
        self.output_text.config(state="disabled")

# --------------------
# Точка входу
# --------------------
if __name__ == "__main__":
    app = CICDApp()
    app.mainloop()
