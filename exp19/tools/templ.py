"""Drain-lite: a log -> its templates (numbers, paths, hex, quoted -> <*>), counts, line ranges, phases."""
import re, sys
MASK = [(re.compile(r"'[^']*'|\"[^\"]*\""), "<s>"), (re.compile(r"\b0x[0-9a-f]+\b|\b[0-9a-f]{8,}\b", re.I), "<h>"),
        (re.compile(r"[\w.-]*[/\\][\w./\\-]+"), "<p>"), (re.compile(r"\d+(?:\.\d+)?"), "<n>")]
def mask(l):
    for rx, r in MASK: l = rx.sub(r, l)
    return l.split()
def templates(lines, sim=0.6):
    groups = {}          # (len, first token) -> [template tokens, count, first, last]
    seq = []
    for n, l in enumerate(lines, 1):
        t = mask(l)
        if not t: continue
        key, best = (len(t), t[0]), None
        for g in groups.setdefault(key, []):
            same = sum(a == b for a, b in zip(g[0], t)) / len(t)
            if same >= sim: best = g; break
        if best is None:
            best = [t, 0, n, n, len(sum(groups.values(), []))]; groups[key].append(best)
        else:
            best[0] = [a if a == b else "<*>" for a, b in zip(best[0], t)]
        best[1] += 1; best[3] = n; seq.append(best[4])
    return sorted(sum(groups.values(), []), key=lambda g: g[4]), seq
def phases(seq):  # runs of the same set of templates -> stages
    out, start = [], 0
    for i in range(1, len(seq) + 1):
        if i == len(seq) or (seq[i] not in seq[max(start, i-4):i] and i - start > 0):
            out.append((start + 1, i, sorted(set(seq[start:i])))); start = i
    return out
if __name__ == "__main__":
    lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
    ts, seq = templates(lines)
    print(f"{len(lines)} lines -> {len(ts)} templates")
    for t, c, a, b, i in ts:
        print(f"  T{i:<2} x{c:<4} lines {a}-{b}  {' '.join(t)[:110]}" + ("   <- rare" if c <= 2 and len(lines) > 20 else ""))
