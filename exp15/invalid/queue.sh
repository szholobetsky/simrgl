#!/bin/sh
# exp15 queue: one model at a time (one Ollama), thinking off for every model.
cd "$(dirname "$0")"
P="--param num_predict=3000 --param think=false"
echo "== 1bcoder codex, four steps"
python bench_def.py qwen3.5:2b lfm2.5:8b granite4.1:3b --agents codex $P
echo "== 1bcoder codex, one task"
python bench_def.py granite4.1:3b --agents codex --one $P
echo "== pi, four steps / one task"
python bench_pi.py granite4.1:3b
python bench_pi.py granite4.1:3b --one
echo "== prose"
python bench_story.py gemma3:1b
python bench_story.py lfm2.5:8b
echo "== queue done"
