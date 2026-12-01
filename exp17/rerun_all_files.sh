#!/bin/bash
# Rerun exp17 - exp17.4 on every non-binary tracked file (2026-11-04): the earlier runs had 5 935 files —
# a 300 KB limit dropped src/sqlfluff/dialects/dialect_snowflake.py and CHANGELOG.md, an extension list the
# docs site's json / ts / vue / css. The earlier results are kept as *_5935.*
set -e
cd "$(dirname "$0")/.."
for f in exp17/results_all.md exp17/results_lowlex.md exp17/results_nolex.md exp17/results_multifile.md \
         exp17.1/results.md exp17.2/results.md exp17.2/results_v3_bands.md exp17.3/results.md exp17.4/results.md; do
  [ -f "$f" ] && cp "$f" "${f%.md}_5935.md"
done
cd exp17
for v in "1,1,1 all" "0.2,1,1 lowlex" "0,1,1 nolex"; do
  set -- $v
  python -X utf8 rubricator.py --w "$1" --name "$2" > /dev/null 2>&1
  echo "exp17 $2 done"
done
python -X utf8 - <<'PY' > results_multifile.md
import json, numpy as np
from collections import defaultdict
tasks = [json.loads(l) for l in open('../exp16.5/tasks.jsonl', encoding='utf-8')]
for name in ('all', 'lowlex', 'nolex'):
    t = json.load(open(f'tree_{name}.json', encoding='utf-8'))
    files = {f for n in t for f in n['files']}
    rub = [set(n['files']) for n in t]
    fold = defaultdict(set)
    for f in files:
        p = f.split('/')[:-1]
        for d in range(len(p) + 1):
            fold['/'.join(p[:d])].add(f)
    fold = list(fold.values())
    def sizes(groups):
        out = []
        for task in tasks:
            g = {x for x in task['gold'] if x in files}
            if len(g) < 2:
                continue
            out.append(min(len(s) for s in groups if len(g & s) >= 0.8 * len(g)))
        return out
    r, f = sizes(rub), sizes(fold)
    w = lambda x, n: sum(v <= n for v in x)
    print(f"{name:7} tasks with >=2 files: {len(r)} | median smallest node: rubricator {np.median(r):.0f}, folders {np.median(f):.0f} | "
          f"within <=50: {w(r,50)} vs {w(f,50)} | <=200: {w(r,200)} vs {w(f,200)} | rubricator smaller in {sum(a<b for a,b in zip(r,f))}, folders smaller in {sum(a>b for a,b in zip(r,f))}")
PY
echo "exp17 multifile done"
cd ../exp17.1 && python -X utf8 rubricator2.py > /dev/null 2>&1 && echo "exp17.1 done"
cd ../exp17.2
RUBRICATOR_VARIANT=v3 python -X utf8 rubricator3.py > /dev/null 2>&1
mv results.md results_v3_bands.md && mv tree.json tree_v3_bands.json && echo "exp17.2 v3 done"
RUBRICATOR_VARIANT=v3.1 python -X utf8 rubricator3.py > /dev/null 2>&1 && echo "exp17.2 v3.1 done"
cd ../exp17.3 && python -X utf8 facets.py > /dev/null 2>&1 && echo "exp17.3 / 17.4 done"
