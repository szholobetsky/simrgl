"""exp21.7 - asked after the run (a look, not the frozen test): without sqlfluff; one set of weights for all, chosen on the
older tasks of all three projects; each step alone.  -> out/after.txt"""
import json, os, numpy as np
from math import comb
from tune import GRID, PLAIN, ap, sign, show, HERE
D = json.load(open(os.path.join(HERE, 'out', 'scores.json'))); O, N = D['older'], D['newer']; P = list(O)
from tune import choose
out = open(os.path.join(HERE, 'out', 'after.txt'), 'w', encoding='utf-8')
def say(x): print(x); print(x, file=out)
own = {p: choose(O[p]) for p in P}; V = range(len(GRID)); m = lambda S, v: float(np.mean(ap(S, v)))
two = P[1:]; say('own against plain, SonarQube + Flink only: ' + sign(sum((ap(N[p], PLAIN) for p in two), []), sum((ap(N[p], own[p]) for p in two), [])))
one = max(V, key=lambda v: np.mean([m(O[p], v) / m(O[p], PLAIN) for p in P])); say(f'\none for all, chosen on the older tasks of all three: {show(GRID[one])}')
for p in P: say(f"  {p}: AP plain {m(N[p], PLAIN):.4f}, one for all {m(N[p], one):.4f}, own {m(N[p], own[p]):.4f} | one against plain {sign(ap(N[p], PLAIN), ap(N[p], one))} | own against one {sign(ap(N[p], one), ap(N[p], own[p]))}")
A = lambda f: sum((ap(N[p], f(p)) for p in P), [])
say(f"  all: one against plain {sign(A(lambda p: PLAIN), A(lambda p: one))} | own against one {sign(A(lambda p: one), A(lambda p: own[p]))}")
say('\nwhat each step alone gives on the newer tasks, AP (plain -> )')
for label, g in (('path 10', dict(path=10)), ('definitions 10', dict(defs=10)), ('b 0.4', dict(b=.4)), ('callers 0.3', dict(lines=.3))):
    v = GRID.index({**GRID[PLAIN], **g}); say(f'  {label:15} ' + ' | '.join(f"{p} {m(N[p], PLAIN):.3f} -> {m(N[p], v):.3f} ({sign(ap(N[p], PLAIN), ap(N[p], v))})" for p in P))
