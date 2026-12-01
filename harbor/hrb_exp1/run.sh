#!/bin/bash
# ./run.sh jobs/gpu229.yaml [harbor run options]   — in WSL, from anywhere
# The agent module (bcoder_agent.py) is imported from this folder.
set -e
cd "$(dirname "$0")"
cfg="$1"; shift
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" harbor run -c "$cfg" "$@"
