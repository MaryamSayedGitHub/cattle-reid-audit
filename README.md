# cattle-reid-audit

Independent audit of a vendor cattle re-identification model (task CVCY-DBG2).

## Run everything with ONE command
    uv sync
    $env:KIT="D:\path\to\CVCY-DBG2"      # folder with data/, embeddings/, vendor/   (Linux/Mac: export KIT=...)
    uv run python src\check_env.py     # optional: checks Python, packages and the KIT folder, prints clear errors
    uv run python run_all.py

Windows shortcut (setup check + full run + tests):  `.\run_all.ps1 -Kit "D:\path\to\CVCY-DBG2"`

The command runs the scripts below in order (three `pair_grid.py` image grids included) and then builds the report. Seeds are fixed, so every number reproduces
(checked: re-running changes no value in outputs/*.json). Run time: about 1-2 minutes (measured 71 s on a 1-CPU machine).
The run needs `data/` (metadata, and the images for brightness and figures), `embeddings/` and `vendor/splits.csv`, not only `embeddings/`.

## Tests
    uv sync                      # installs pytest and pypdf (dev group)
    uv run pytest -q             # 32 tests: metric definitions, embedding alignment, leakage, threshold logic, report numbers
Tests that need the kit are skipped (not failed) when KIT is unset; tests that read outputs/ are skipped until `run_all.py` has run.
`tests/test_report_numbers.py` compares the key numbers printed in the PDF with the JSON value each one comes from.

## Or step by step (Windows PowerShell, uv)
    uv sync
    $env:KIT="D:\path\to\CVCY-DBG2"      # folder that contains data/, embeddings/, vendor/
    uv run python src\audit_vendor.py
    uv run python src\open_set_preview.py
    uv run python src\check_081_136.py
    uv run python src\pair_grid.py cow_068 cow_115 6      # also: cow_081 cow_136 6  and  cow_068 cow_017 6
    uv run python src\run_protocol.py
    uv run python src\herd_growth.py
    uv run python src\check_videos.py
    uv run python src\robustness.py
    uv run python src\check_mislabels.py
    uv run python src\per_cow_lighting.py
    uv run python src\tau_rule.py
    uv run python report\build_report.py     # reportlab is already a dependency (pyproject.toml)
Linux/Mac alternative: `KIT=/path/to/CVCY-DBG2 python3 run_all.py` (`run_all.sh` is kept for compatibility).

## Files
| file | what it does |
|---|---|
| src/load.py | loads metadata, embeddings (checks row order) and the vendor split; clear errors if KIT is wrong; `final_tau()` reads the chosen threshold from outputs |
| src/check_env.py | environment and input check (no files written) |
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
| report/build_report.py | builds report/audit_report.pdf (4 pages + 1-page memo) from outputs/; percentages use one half-up rounding function |
| tests/ | pytest suite (see Tests) |
| run_all.ps1 | Windows wrapper: setup check, full run, tests |
| outputs/ | claims.csv, data_issues.csv, json results, figures |

## Result in one line
Chosen threshold: **0.58** (herd of about 20 cows, 1% silent-error target, 5% strangers assumed). For other herd sizes use tau = 0.23 + 0.117*ln(N), validated for N = 4..20 only (outputs/step9_tau_rule.json).
