#!/usr/bin/env bash
# One command:  KIT=/path/to/CVCY-DBG2 bash run_all.sh      (Windows: see README, use `uv run python ...`)
set -e
cd "$(dirname "$0")/src"
python3 audit_vendor.py     > /dev/null   # step 1: reproduce vendor numbers + leakage
python3 open_set_preview.py > /dev/null   # step 1b: quick open-set preview
python3 check_081_136.py    > /dev/null   # step 3b: id-switch evidence
python3 run_protocol.py     > /dev/null   # step 3+4: fair protocol, threshold, uncertainty, figures
python3 herd_growth.py      > /dev/null   # step 4b: herd growth
python3 check_videos.py     > /dev/null   # step 5: multi-cow videos are not a labelling problem
python3 robustness.py       > /dev/null   # step 6: stability under different time windows
python3 check_mislabels.py  > /dev/null   # step 7: image-level label scan
python3 per_cow_lighting.py > /dev/null   # step 8: per-cow results + lighting proxy
python3 tau_rule.py         > /dev/null   # step 9: threshold rule by herd size
python3 ../report/build_report.py > /dev/null   # report + memo PDF
echo "done -> outputs/"
