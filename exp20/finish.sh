#!/bin/sh
# exp20: finish both projects for the granite3b retellings, unattended.
export BOYAN_PROGRESS=0 PYTHONIOENCODING=utf-8
cd /c/Projects/simrgl/exp20
log() { echo "$(date '+%H:%M:%S') $*" >> logs/finish.log; }
log "start"
# flink queries: wait until flink retellings begin, then the incremental loop (it ends at 200)
until [ -s flink/generalized_granite3b.jsonl ]; do sleep 60; done
log "flink retelling started"
sh loop_queries.sh flink granite3b > logs/queries_flink_granite3b.log 2>&1 &
# sonar: queries complete -> evaluate
until [ "$(wc -l < sonar/queries_granite3b.jsonl 2>/dev/null || echo 0)" -ge 200 ]; do sleep 60; done
log "sonar queries 200, evaluating"
python -u evaluate.py sonar --tag granite3b > logs/eval_sonar_granite3b.log 2>&1 && log "sonar done" || log "sonar evaluate FAILED"
# flink: queries complete + bge-large embeddings cached -> evaluate
until [ "$(wc -l < flink/queries_granite3b.jsonl 2>/dev/null || echo 0)" -ge 200 ] && grep -q "bge-large files" logs/emb_flink.log; do
  grep -q Traceback logs/emb_flink.log && { log "flink embeddings FAILED"; break; }
  sleep 60; done
log "flink queries 200, evaluating"
python -u evaluate.py flink --tag granite3b > logs/eval_flink_granite3b.log 2>&1 && log "flink done" || log "flink evaluate FAILED"
log "all finished"
