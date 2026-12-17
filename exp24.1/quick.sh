#!/bin/bash
# the scouting run, once, nothing is resumed: bash quick.sh host minutes model ...
h=$1; t=$2; shift 2; cd /c/Projects/simrgl/exp24.1
for m in "$@"; do echo "$(date +%H:%M) $m" >> quick/log_$h.txt; timeout ${t}m python run.py $h $m --quick >> quick/log_$h.txt 2>&1; done; echo "$(date +%H:%M) ALL DONE" >> quick/log_$h.txt
