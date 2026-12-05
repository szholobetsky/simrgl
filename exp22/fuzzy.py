"""exp22 — find the place of a model's OLD fragment in the text when it is not quoted exactly (the author's idea).

Both are reduced to their letters and digits (lower case, no spaces, no punctuation), each kept with its place in
the original. A candidate span [i, j) of the text is scored by how many characters match from OLD's start at i
plus how many match from OLD's end at j — the middle may be changed in any way. The best: the largest
start + end match; then the longest common run in the middle; then the length closest to OLD's. Mapped back to
the original text; the quotes / stops at OLD's edges are taken in when the text has them there.

find(text, old) -> {"start", "end", "score", "share", "ties"} or None
"""
from difflib import SequenceMatcher


def letters(s):
    chars, where = [], []
    for k, c in enumerate(s):
        if c.isalnum():
            chars.append(c.lower()); where.append(k)
    return "".join(chars), where


def find(text, old, min_share=0.3, min_chars=6, min_edge=2):
    t, tw = letters(text)
    o, _ = letters(old)
    n, m = len(t), len(o)
    if not m or not n:
        return None
    pre = [0] * (n + 1)                      # pre[i]: characters of o matching from t[i]
    for i in range(n):
        k = 0
        while k < m and i + k < n and t[i + k] == o[k]:
            k += 1
        pre[i] = k
    suf = [0] * (n + 1)                      # suf[j]: characters of o's end matching t up to j
    for j in range(1, n + 1):
        k = 0
        while k < m and j - 1 - k >= 0 and t[j - 1 - k] == o[m - 1 - k]:
            k += 1
        suf[j] = k
    lo, hi = max(1, m // 2), int(m * 1.5) + 10
    cands = []
    for i in range(n):
        for j in range(i + lo, min(n, i + hi) + 1):
            L = j - i
            score = min(pre[i] + suf[j], m, L)
            # both edges must be found, unless the whole of OLD is there
            if score and (score == m or (pre[i] >= min_edge and suf[j] >= min_edge)):
                cands.append((score, i, j))
    if not cands:
        return None
    top = max(c[0] for c in cands)
    best = [c for c in cands if c[0] == top]
    if len(best) > 1:                        # 2nd: the longest run shared in the middle; 3rd: length nearest m
        def key(c):
            _, i, j = c
            run = SequenceMatcher(None, t[i:j], o, autojunk=False).find_longest_match(0, j - i, 0, m).size
            return (run, -abs((j - i) - m))
        ranked = sorted(best, key=key, reverse=True)
        ties = sum(1 for c in ranked if key(c) == key(ranked[0]))
        score, i, j = ranked[0]
    else:
        ties = 1
        score, i, j = best[0]
    if score < max(min_chars, min_share * m) and score < m:
        return None
    start, end = tw[i], tw[j - 1] + 1
    a = next((k for k, c in enumerate(old) if c.isalnum()), 0)
    b = next((k for k in range(len(old) - 1, -1, -1) if old[k].isalnum()), len(old) - 1)
    head, tail = old[:a].strip(), old[b + 1:].strip()
    while head and start > 0 and text[start - 1] == head[-1]:      # « before the first letter
        start -= 1; head = head[:-1]
    while tail and end < len(text) and text[end] == tail[0]:        # ». after the last letter
        end += 1; tail = tail[1:]
    for o_, c_ in (("«", "»"), ("(", ")"), ("“", "”")):      # a pair cut in half by the span: take the other half
        seg = text[start:end]
        if seg.count(c_) > seg.count(o_) and start > 0 and text[start - 1] == o_:
            start -= 1
        seg = text[start:end]
        if seg.count(o_) > seg.count(c_) and end < len(text) and text[end] == c_:
            end += 1
    return {"start": start, "end": end, "score": score, "share": round(score / m, 2), "ties": ties}


if __name__ == "__main__":
    para = ("«Ромео і Джульєтту» часто переносять у сучасні декорації, а «Макбета» екранізували понад десять "
            "разів. Мова Шекспіра здається складною.")
    for old in ["Ромео і Джульєтту часто переносять у сучасні декорації, а «Макбета» екранізували понад десять разів.",
                "«Ромео і Джульєтту» часто переносять у нові декорації, а Макбета екранізували понад 10 разів.",
                "Мова Шекспіра здається складною", "щось зовсім інше тут"]:
        r = find(para, old)
        print(r, "->", repr(para[r["start"]:r["end"]]) if r else None)
