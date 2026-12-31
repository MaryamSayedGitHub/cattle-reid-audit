# cattle-reid-audit

Independent audit of a vendor cattle re-identification model (task CVCY-DBG2): are the vendor's claims true, what will the
farm gate actually experience, and which threshold should it run at.

**Verdict: conditional go, with human review of every "unknown".** The vendor's 99.7% rank-1 is arithmetically correct but
comes from a test that reuses the training cows. On cows the model never saw, with strangers at the gate, the vendor's
threshold of 0.28 accepts 92.3% of strangers as registered cows. At our threshold of **0.58**, about 1 passage in 100 is
logged as the wrong cow and about 1 in 5 goes to a person.

Full report with the memo for the farm manager: [report/audit_report.pdf](report/audit_report.pdf) (5 pages, then an appendix with
the pipeline and every figure in large size with a short explanation).
Deliverables: [outputs/claims.csv](outputs/claims.csv), [outputs/data_issues.csv](outputs/data_issues.csv).

## The pipeline

![Pipeline](outputs/figures/pipeline.png)

`run_all.py` starts the scripts in this order. Each step writes to `outputs/`; later steps read from there.

![Protocol](outputs/figures/protocol.png)

Which cows and which dates the fair protocol (step 4) uses.

## Results

| Measure (herd of 21 never-trained cows, 5% strangers) | Vendor threshold 0.28 | Our threshold 0.58 |
|---|---|---|
| Stranger logged as a registered cow | 92.3% (75.0-99.8%) | 7.6% (4.3-11.6%) |
| Silent error: passage logged as the wrong cow | 6.7% (4.6-10.4%) | 1.0% (0.4-1.6%) |
| Sent to a person ("unknown") | 0.4% | 19.7% (14.5-25.4%) |
| Logged correctly without help | not reported | 79.4% (73.4-84.8%) |

Vendor column: 2.5-97.5% range over 500 random animal-level splits. Our column: cow-level bootstrap (2,000 resamples), because
images of one cow are not independent. Source: `outputs/step3_protocol.json`.

### Why the vendor's numbers do not describe the farm

`vendor/prepare_data.py` line 27 splits **images**, not animals, so all 94 test cows are also in training, and 61.6% of test
images have the same cow in the same video in the training set. The 0.28 threshold was chosen on that test set, which holds
no unregistered animal. Of 13 claims: 4 supported, 6 true as numbers but misleading as conclusions, 1 contradicted
("test animals are never seen"), 2 cannot be checked with the data provided (outdoor lighting, 500-cow herds).

### Registered cows and strangers overlap, and 0.28 sits inside the strangers

![Score separation](outputs/figures/score_separation.png)

Best cosine similarity to the registered herd, for registered cows (orange) and strangers (blue), on 37 cows the model never
trained on. The vendor's 0.28 (red) lies in the bulk of the stranger scores, so almost every stranger is accepted.

### Confusion matrix, stage by stage

`src/evaluation_pipeline.py` scores the same known / unknown decision in three stages. Known = registered in the gallery.

| Stage | Threshold | Known accuracy | Unknown accuracy | Balanced |
|---|---|---|---|---|
| 1. Vendor test: the 94 trained cows, new images | 0.28 | 99.7% | not tested | - |
| 2. Same gallery, 51 never-trained ids added as unknown | 0.28 | 99.7% | 0.0% | 49.8% |
| 3. Fair protocol, before | 0.28 | 97.4% | 8.7% | 53.1% |
| 3. Fair protocol, after | chosen per split (median 0.58) | 83.5% | 92.4% | 88.0% |

Known accuracy = registered cow logged under its own id. Unknown accuracy = stranger called "unknown". Balanced = their mean.

![Stage 1: the vendor test has no unknown cow](outputs/figures/eval_1_vendor_test.png)

![Stage 2 confusion matrix](outputs/figures/eval_2_unseen_cows.png)

Stage 2: the vendor's own setup never says "unknown". All 2,376 images of the 51 new ids are accepted as registered cows.

![Before and after](outputs/figures/eval_3_before_after.png)

Stage 3: false positives fall from 91.3% to 7.6%; the price is that 15.8% of registered-cow images go to a person. These cells
pool all images of the 500 splits; the 92.3% in the results table is the median split.

![Four thresholds](outputs/figures/eval_3a_four_thresholds.png)

Four example thresholds on the calibration part. 0.28 and 0.40 miss the 1% silent-error target; 0.70 meets it but sends half
of the passages to a person; 0.58 sits at it (1.0%) with far less review. The protocol itself tries 80 thresholds, never on the test part.

Plain accuracy is not used to choose: with 5% strangers it favours the vendor threshold (93.0% vs 84.0%), because strangers are
rare and a check by a person counts the same as a wrong name. Source: `outputs/evaluation_pipeline.json`.

### Choosing the threshold

![Trade-off vs threshold](outputs/figures/threshold_tradeoff.png)

Raising the threshold lowers silent errors (red) and sends more passages to a person (blue). For each of 500 splits, the
smallest threshold with silent error at most 1% is picked on calibration cows and dates, then scored on different cows and
later dates. The median is 0.58 (range 0.47-0.65). The 1% target and the 5% stranger share are assumptions to agree with the farm.

### Bigger herd, more wrong matches

![Herd growth](outputs/figures/herd_growth.png)

At a fixed 0.58, silent error rises from 0.1% with 4 cows to 1.2% with 28 (measured). Grey points are a model extrapolation,
not a measurement: about 4% at 100 cows and 19% at 500. The vendor's "up to 500 cows" claim is not supported.

![Threshold rule](outputs/figures/tau_rule.png)

A threshold that grows with herd size, tau = 0.24 + 0.116·ln(N), keeps silent error near 1% for 4 to 20 cows on the test
window. On fully separate cows it gives 1.1-1.3%, so it is slightly optimistic. Above 20 cows it is not validated.

### Data problems, with image evidence

| Affected ids | Problem | Data or model |
|---|---|---|
| cow_083 | Two different cows under one id: 51 and 56 images, similarity 0.09 across the groups. The second one gets the id cow_083b in `src/load.py` | Data |
| cow_081, cow_136 | Probable id switch on 2020-02-20: never seen on the same day, and 14 of 17 cow_081 images match cow_136 best | Data |
| cow_068, cow_115 | Probable duplicate identity: same coat pattern, cross-similarity 0.77 vs 0.74-0.81 within each | Data |
| img_01714 (labelled cow_095) | Probably mislabelled: similarity 0.011 to its own label, 0.964 to cow_001 | Data |
| cow_139, cow_053, cow_060, cow_090 and others | A few cows cause most errors; averages hide them | Model |

![The two cows stored as cow_083](outputs/figures/pair_cow_083_cow_083b.png)

The two cows that were stored as cow_083: different coat patterns, present on the same dates.

![cow_081 vs cow_136](outputs/figures/pair_cow_081_cow_136.png)

cow_081 (top) and cow_136 (bottom), sorted by date: the same body pattern under two ids on consecutive date ranges.

![img_01714](outputs/figures/mislabel_img_01714.png)

img_01714 next to other cow_095 images and cow_001 images. The two cows look alike to the eye; the evidence is the embedding similarity.

![Per-cow accuracy and lighting](outputs/figures/per_cow_lighting.png)

Left: share of each cow's passages logged correctly without help at 0.58 (mean 85%, worst cow 52%). Right: darker images do
worse (80% vs 92%), but the intervals overlap and brightness is mixed up with cow and day, so this is a hint, not a finding.

![Multi-cow video](outputs/figures/video_vid_0926.png)

839 videos hold more than one animal. They are multi-cow clips, not label errors: different cows in one video have median
similarity 0.002, the same cow 0.897.

## Run everything with one command
    uv sync
    $env:KIT="D:\path\to\CVCY-DBG2"      # folder with data/, embeddings/, vendor/   (Linux/Mac: export KIT=...)
    uv run python src\check_env.py     # optional: checks Python, packages and the KIT folder, prints clear errors
    uv run python run_all.py

Windows shortcut (setup check + full run + tests):  `.\run_all.ps1 -Kit "D:\path\to\CVCY-DBG2"`

The command runs the scripts below in order (four `pair_grid.py` image grids included) and then builds the report. Seeds are
fixed, so every number reproduces (re-running changes no value in outputs/*.json). Run time: about 1-4 minutes depending on the machine.
The run needs `data/` (metadata, and the images for brightness and figures), `embeddings/` and `vendor/splits.csv`, not only `embeddings/`.

## Tests
    uv sync                      # installs pytest and pypdf (dev group)
    uv run pytest -q             # 40 tests: metric definitions, evaluation pipeline, embedding alignment, leakage, threshold logic, report numbers, score_new
Tests that need the kit are skipped (not failed) when KIT is unset; tests that read outputs/ are skipped until `run_all.py` has run.
`tests/test_report_numbers.py` compares the key numbers printed in the PDF with the JSON value each one comes from.

## Or step by step (Windows PowerShell, uv)
    uv sync
    $env:KIT="D:\path\to\CVCY-DBG2"      # folder that contains data/, embeddings/, vendor/
    uv run python src\audit_vendor.py
    uv run python src\open_set_preview.py
    uv run python src\check_videos.py
    uv run python src\check_mislabels.py
    uv run python src\check_081_136.py
    uv run python src\pair_grid.py cow_068 cow_115 6      # also: cow_081 cow_136 6, cow_068 cow_017 6, cow_083 cow_083b 6
    uv run python src\run_protocol.py
    uv run python src\evaluation_pipeline.py
    uv run python src\robustness.py
    uv run python src\herd_growth.py
    uv run python src\per_cow_lighting.py
    uv run python src\tau_rule.py
    uv run python report\build_report.py     # reportlab is already a dependency (pyproject.toml)
Linux/Mac alternative: `KIT=/path/to/CVCY-DBG2 python3 run_all.py` (`bash run_all.sh` calls the same `run_all.py`).

## New data (hidden check, or data given in the follow-up session)
Needs only `data/metadata.csv` and `embeddings/` (no vendor files, no images). Time windows are taken from the new data's own dates.

    $env:KIT="D:\path\to\NEW_KIT"
    uv run python src\score_new.py                              # automatic split: registered herd / strangers by animal, threshold 0.58
    uv run python src\score_new.py --gallery g.csv --probes p.csv   # explicit registered herd and passages to score
    uv run python src\score_new.py --rule                       # threshold from the herd-size rule tau(N)
    uv run python src\score_new.py --tau 0.62                   # any threshold on the 0.01 grid
    uv run python src\score_new.py --target 0.005 --share 0.2   # changed requirement: re-choose tau on a calibration split, score on the rest

Output: `outputs/new_decisions.csv` (one decision per passage) and `outputs/new_summary.json` (farm numbers with a cow-level
bootstrap when labels are present).

## Files
| file | what it does |
|---|---|
| src/load.py | loads metadata, embeddings (checks row order) and the vendor split; splits cow_083 into its two cows (`fix_labels`); clear errors if KIT is wrong; `final_tau()` reads the chosen threshold from outputs |
| src/check_env.py | environment and input check (no files written) |
| src/audit_vendor.py | reproduces vendor numbers; measures leakage; counts never-trained animals |
| src/open_set_preview.py | first look at unregistered animals vs herd size |
| src/pair_grid.py | image grids for suspected duplicate ids |
| src/check_081_136.py | numeric evidence of an id switch |
| src/protocol.py | fair open-set protocol (library) |
| src/run_protocol.py | 500 random animal-level splits, threshold choice, uncertainty, figures |
| src/evaluation_pipeline.py | confusion matrix and accuracy in 3 stages: vendor test, 51 unseen ids added, fair protocol (four example thresholds, then before/after the change) |
| src/check_videos.py | shows the 839 multi-animal videos are multi-cow clips (not label errors); same-cow-same-video leakage |
| src/check_mislabels.py | image-level label scan: 1 strong mislabel candidate (img_01714) |
| src/per_cow_lighting.py | per-cow accuracy table and brightness (lighting proxy) check, cow-level bootstrap |
| src/score_new.py | applies the threshold to new data (see "New data") |
| src/tau_rule.py | threshold rule tau(herd size): fit on calibration window, validate on test window + cow-disjoint cross-check; target and stranger share are parameters |
| src/robustness.py | repeats the protocol with 5 different time-window settings |
| src/herd_growth.py | herd size 4..28 + labelled extrapolation + figure |
| report/build_report.py | builds report/audit_report.pdf (4 pages + 1-page memo + appendix) from outputs/; percentages use one half-up rounding function |
| report/diagrams.py | draws the pipeline and protocol diagrams (called by build_report.py) |
| tests/ | pytest suite (see Tests) |
| run_all.ps1 | Windows wrapper: setup check, full run, tests |
| outputs/ | claims.csv, data_issues.csv, json results, figures |

## Corrections after the first submission
* The threshold grid started at 0.30, so results "at the vendor's 0.28" were computed at 0.30. The grid now starts at 0.20 and
  `protocol.at()` refuses a threshold that is not on the grid. At the true 0.28: strangers accepted 91.7% (76.8-99.5%),
  silent error 6.6% (4.6-10.3%), previously reported as 87% and 6.4%. The conclusion is unchanged (the vendor threshold is worse).
  No other number changed except the lower end of the threshold range in the 1%-strangers sensitivity run (0.30 -> 0.20, median 0.54 unchanged).
* `run_all.sh` now calls `run_all.py` (it skipped the three image grids before).
* cow_083 was reported as a model failure. All 107 images were checked by eye: it is two different cows under one id. The second
  cow now has its own id (`src/load.py`; the kit files are not changed), so 51 never-trained ids are 52 cows and 37 are usable (was 36).
  Silent error 1.1% -> 1.0%, sent to a person 18.5% -> 19.7%, strangers accepted 8.0% -> 7.6%, threshold 0.58 unchanged. The numbers in
  the first correction above are the ones from before this fix.
* Added `src/score_new.py` for new data, with time windows derived from the data instead of fixed 2020 dates.

## Limits
37 never-trained cows, one farm, two months, indoor images taken 12:00-15:xx only. The 5% stranger share and the 1% silent-error
target are assumptions. The model weights are not in the kit, so the model is audited through its embeddings only.
