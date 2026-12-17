#!/bin/bash
# after exp24's queue on this machine: bash queue.sh laptop|229|panteon host model ...
n=$1; h=$2; shift 2; until grep -q "QUEUE DONE" ../exp24/out/queue_$n.txt; do sleep 60; done
for m in "$@"; do python run.py $h $m > "out/log_$(echo $m | tr ':/' '__').txt" 2>&1 || echo "FAILED $m"; done; echo "QUEUE DONE $n"
