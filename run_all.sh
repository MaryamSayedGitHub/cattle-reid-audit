#!/usr/bin/env bash
# Linux/Mac:  KIT=/path/to/CVCY-DBG2 bash run_all.sh
# Same pipeline as run_all.py (kept as one list of steps there, so the two can never drift apart).
set -e
cd "$(dirname "$0")"
exec python3 run_all.py "$@"
