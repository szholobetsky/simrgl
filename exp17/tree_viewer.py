"""A desktop viewer of a rubricator tree (exp17 / exp17.1 tree*.json) as a collapsible tree.

    python tree_viewer.py [tree.json]        (no argument: an empty window — press Open)

tree.json = a list of nodes in preorder, each {"depth", "name", "score", "alt", "files"}; a node's parent
is the latest node one level up. Open — another tree without restarting. The left pane: the tree (click ▸
to unfold, or double-click); columns — files, nameability (how well the name fits every child and not the
siblings, 0–1), other name candidates. The right pane: the files of the selected node. Search: nodes whose
name or alternatives hold the text, or — with a "/" — nodes that contain a file whose path holds it; Enter
jumps to the next match. Only the standard library (tkinter); no build step.
"""
from __future__ import annotations

import json
import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    nodes = json.load(open(path, encoding="utf-8"))
    parents, stack = [], []
    for i, n in enumerate(nodes):
        while stack and nodes[stack[-1]]["depth"] >= n["depth"]:
            stack.pop()
        parents.append(stack[-1] if stack else None)
        stack.append(i)
    return nodes, parents


class Viewer:
    def __init__(self, root, path=None):
        self.root = root
        self.nodes, self.parents, self.path = [], [], None
        self.hits, self.hit, self.last_q = [], -1, None
        root.title("rubricator tree")
        root.geometry("1250x720")
        top = ttk.Frame(root)
        top.pack(fill="x", padx=6, pady=4)
        ttk.Button(top, text="Open…", command=self.ask_open).pack(side="left")
        ttk.Label(top, text="  find (name; /path for files):").pack(side="left")
        self.q = tk.StringVar()
        e = ttk.Entry(top, textvariable=self.q, width=40)
        e.pack(side="left", padx=4)
        e.bind("<Return>", self.find)
        ttk.Button(top, text="Find", command=self.find).pack(side="left")
        self.status = ttk.Label(top, text="no tree — press Open")
        self.status.pack(side="left", padx=10)
        pane = ttk.PanedWindow(root, orient="horizontal")
        pane.pack(fill="both", expand=True)
        left = ttk.Frame(pane)
        self.tv = ttk.Treeview(left, columns=("files", "score", "alt"), show="tree headings")
        for col, txt, w in (("#0", "name", 300), ("files", "files", 70), ("score", "nameability", 90),
                            ("alt", "other names", 260)):
            self.tv.heading(col, text=txt)
            self.tv.column(col, width=w, stretch=(col in ("#0", "alt")))
        sb = ttk.Scrollbar(left, orient="vertical", command=self.tv.yview)
        self.tv.configure(yscrollcommand=sb.set)
        self.tv.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        right = ttk.Frame(pane)
        self.title = ttk.Label(right, text="select a node", font=("TkDefaultFont", 10, "bold"))
        self.title.pack(anchor="w", padx=4)
        self.files = tk.Listbox(right)
        sb2 = ttk.Scrollbar(right, orient="vertical", command=self.files.yview)
        self.files.configure(yscrollcommand=sb2.set)
        self.files.pack(side="left", fill="both", expand=True)
        sb2.pack(side="right", fill="y")
        pane.add(left, weight=3)
        pane.add(right, weight=2)
        self.tv.bind("<<TreeviewSelect>>", self.show)
        root.bind("<Control-o>", lambda _: self.ask_open())
        if path:
            self.open(path)

    def ask_open(self):
        start = os.path.dirname(self.path) if self.path else HERE
        path = filedialog.askopenfilename(title="a rubricator tree.json", initialdir=start,
                                          filetypes=[("tree json", "*.json"), ("all files", "*.*")])
        if path:
            self.open(path)

    def open(self, path):
        try:
            nodes, parents = load(path)
            if not nodes or not all(k in nodes[0] for k in ("depth", "name", "files")):
                raise ValueError("not a rubricator tree (needs depth, name, files per node)")
        except Exception as e:
            messagebox.showerror("Open", f"{path}\n\n{e}")
            return
        self.nodes, self.parents, self.path = nodes, parents, path
        self.hits, self.hit, self.last_q = [], -1, None
        self.tv.delete(*self.tv.get_children())
        self.files.delete(0, "end")
        self.title.config(text="select a node")
        for i, n in enumerate(nodes):
            p = parents[i]
            self.tv.insert("" if p is None else str(p), "end", iid=str(i), text=n["name"],
                           values=(len(n["files"]), f"{n.get('score', 0):.2f}", ", ".join(n.get("alt", [])[1:])),
                           open=n["depth"] == 0)
        rel = os.path.join(os.path.basename(os.path.dirname(os.path.abspath(path))), os.path.basename(path))
        self.root.title(f"rubricator tree — {rel}")
        self.status.config(text=f"{len(nodes)} nodes, {len(nodes[0]['files'])} files")

    def show(self, _=None):
        sel = self.tv.selection()
        if not sel:
            return
        n = self.nodes[int(sel[0])]
        self.title.config(text=f"{n['name']} — {len(n['files'])} files (depth {n['depth']})")
        self.files.delete(0, "end")
        for f in sorted(n["files"]):
            self.files.insert("end", f)

    def find(self, _=None):
        q = self.q.get().strip().lower()
        if not q or not self.nodes:
            return
        if q != self.last_q:
            if q.startswith("/"):
                part = q[1:]
                hits = [i for i, n in enumerate(self.nodes) if any(part in f.lower() for f in n["files"])]
                hits = [i for i in hits if not any(self.parents[j] == i for j in hits)]   # the deepest ones
            else:
                hits = [i for i, n in enumerate(self.nodes)
                        if q in n["name"].lower() or any(q in a.lower() for a in n.get("alt", []))]
            self.hits, self.hit, self.last_q = hits, -1, q
        if not self.hits:
            self.status.config(text="no match")
            return
        self.hit = (self.hit + 1) % len(self.hits)
        i = self.hits[self.hit]
        p = self.parents[i]
        while p is not None:
            self.tv.item(str(p), open=True)
            p = self.parents[p]
        self.tv.selection_set(str(i))
        self.tv.see(str(i))
        self.status.config(text=f"match {self.hit + 1} of {len(self.hits)}")


def main():
    root = tk.Tk()
    Viewer(root, sys.argv[1] if len(sys.argv) > 1 else None)
    root.mainloop()


if __name__ == "__main__":
    main()
