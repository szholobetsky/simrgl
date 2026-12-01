#!/bin/bash
# exp20 on sqlfluff, every step in order (2026-11-30); panteon is used only by subst.py, one process
set -e
cd /c/Projects/simrgl/exp20
echo "== cut $(date +%T)"; python -u cut.py sqlfluff
echo "== map $(date +%T)"; svitovyd index /c/Projects/Data/exp20/sqlfluff/repo --name sqlfluff
echo "== boyan $(date +%T)"; python -u build_boyan.py sqlfluff
echo "== queries2 $(date +%T)"; python -u queries2.py sqlfluff
echo "== subst $(date +%T)"; python -u subst.py sqlfluff
echo "== subst_eval $(date +%T)"; python -u subst_eval.py sqlfluff
cp subst_eval_ministral3b.md subst_eval_ministral3b_sqlfluff.md
echo "== done $(date +%T)"
