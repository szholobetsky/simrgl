"""Print the agent's last reply (and its actions) from each transcript of a model: python last_reply.py <model dir> [n,n]"""
import glob
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
d = sys.argv[1]
only = {int(x) for x in sys.argv[2].split(",")} if len(sys.argv) > 2 else None
for p in sorted(glob.glob(os.path.join(d, "[0-9][0-9]_*.txt"))):
    n = int(os.path.basename(p)[:2])
    if only and n not in only:
        continue
    t = open(p, encoding="utf-8", errors="replace").read()
    q = re.search(r"^# \[(\w+)\] (\S+): (.*)$", t, re.M)
    secs = re.search(r"^# ([\d.]+) s$", t, re.M)
    blocks = re.split(r"─── AI ─+", t)
    last = blocks[-1] if len(blocks) > 1 else ""
    last = re.split(r"\n\[keep_process\]|\n  Add to main context", last)[0].strip()
    acts = re.findall(r"\[keep_process\] action: (\S+(?: \S+)?)", t)
    turns = len(re.findall(r"── turn \d+/", t))
    print(f"##### {os.path.basename(p)} [{q.group(1) if q else '?'}] {q.group(3) if q else ''}")
    print(f"      {secs.group(1) if secs else '?'} s, {turns} turn(s), actions: {' | '.join(acts)[:200]}")
    print("      " + re.sub(r"\s+", " ", last)[:1100])
    print()
