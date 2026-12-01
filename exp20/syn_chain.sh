#!/bin/sh
# exp20: wrong-synonym retellings on 192.168.0.229 (GPU, 6 GB), one model after the other
cd /c/Projects/simrgl/exp20
H=http://192.168.0.229:11434
python -u generalize.py sonar flink --style synonym --model ministral-3:3b --host $H --tag syn_ministral3b && \
python -u generalize.py sonar flink --style synonym --model llama3.1:8b-instruct-q4_K_S --host $H --tag syn_llama8b && \
echo "$(date +%T) synonyms done"
