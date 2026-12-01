# cattle-reid-audit

Independent audit of a vendor cattle re-identification model (task CVCY-DBG2).

## Run everything with ONE command
    uv sync
    $env:KIT="D:\path\to\CVCY-DBG2"      # folder with data/, embeddings/, vendor/   (Linux/Mac: export KIT=...)
    uv run python run_all.py

The command runs the ten scripts below in order and then builds the report. Seeds are fixed, so every number reproduces. Run time: about 2 minutes.

## Or step by step (Windows PowerShell, uv)
    uv sync
    $env:KIT="D:\path\to\CVCY-DBG2"      # folder that contains data/, embeddings/, vendor/
    uv run python src\audit_vendor.py
    uv run python src\open_set_preview.py
    uv run python src\check_081_136.py
    uv run python src\run_protocol.py
    uv run python src\herd_growth.py
    uv run python src\check_videos.py
    uv run python src\robustness.py
    uv run python src\check_mislabels.py
    uv run python src\per_cow_lighting.py
    uv run python src\tau_rule.py
    uv run python report\build_report.py     # needs reportlab: uv add reportlab
Linux/Mac alternative: `KIT=/path/to/CVCY-DBG2 bash run_all.sh`.

## Files
| file | what it does |
|---|---|
| src/load.py | loads metadata, embeddings (checks row order) and the vendor split |
| src/audit_vendor.py | reproduces vendor numbers; measures leakage; counts never-trained animals |
| src/open_set_preview.py | first look at unregistered animals vs herd size |
| src/pair_grid.py | image grids for suspected duplicate ids |
| src/check_081_136.py | numeric evidence of an id switch |
| src/protocol.py | fair open-set protocol (library) |
| src/run_protocol.py | 500 random animal-level splits, threshold choice, uncertainty, figures |
| src/check_videos.py | shows the 839 multi-animal videos are multi-cow clips (not label errors); same-cow-same-video leakage |
| src/check_mislabels.py | image-level label scan: 1 strong mislabel candidate (img_01714) |
| src/per_cow_lighting.py | per-cow accuracy table and brightness (lighting proxy) check, cow-level bootstrap |
| src/tau_rule.py | threshold rule tau(herd size): fit on calibration window, validate on test window + cow-disjoint cross-check; target and stranger share are parameters |
| src/robustness.py | repeats the protocol with 5 different time-window settings |
| src/herd_growth.py | herd size 4..28 + labelled extrapolation + figure |
| report/build_report.py | builds report/audit_report.pdf (4 pages + 1-page memo) from outputs/ |
| outputs/ | claims.csv, data_issues.csv, json results, figures |

## Result in one line
Chosen threshold: **0.58** (herd of about 20 cows, 1% silent-error target, 5% strangers assumed). For other herd sizes use tau = 0.23 + 0.117*ln(N), validated for N = 4..20 only (outputs/step9_tau_rule.json).
