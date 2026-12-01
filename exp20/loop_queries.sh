#!/bin/sh
# exp20: rebuild <p>/queries.jsonl while the generalizer works (boyan's answers cached); stops when all 200 are in.
p=$1
export BOYAN_PROGRESS=0 PYTHONIOENCODING=utf-8
while true; do
  python -u queries.py $p $2 2>&1 | grep -v -i warn | tail -1
  n=$(wc -l < $p/queries${2:+_$2}.jsonl)
  [ "$n" -ge 200 ] && break
  sleep 120
done
