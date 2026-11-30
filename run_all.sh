#!/usr/bin/env bash
# One command: bash run_all.sh   (optionally KIT=/path/to/CVCY-DBG2)
set -e
cd "$(dirname "$0")/src"
python3 audit_vendor.py > /dev/null
python3 open_set_preview.py > /dev/null
echo "done -> outputs/"
