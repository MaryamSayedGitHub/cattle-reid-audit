# cattle-reid-audit

Independent audit of a vendor cattle re-identification model (task CVCY-DBG2): are the vendor's claims true, what will the
farm gate actually experience, and which threshold should it run at.

**Verdict: conditional go, with human review of every "unknown".** The vendor's 99.7% rank-1 is arithmetically correct but
comes from a test that reuses the training cows. On cows the model never saw, with strangers at the gate, the vendor's
threshold of 0.28 accepts 96.2% of strangers as registered cows. At our threshold of **0.60**, 1.3 passages in 100 are
logged as the wrong cow (slightly above our 1% target) and almost 1 in 4 goes to a person.

Full report with the memo for the farm manager: [report/audit_report.pdf](report/audit_report.pdf) (5 pages, then an appendix with
the pipeline and every figure in large size with a short explanation).
Deliverables: [outputs/claims.csv](outputs/claims.csv), [outputs/data_issues.csv](outputs/data_issues.csv).

## The pipeline

![Pipeline](outputs/figures/pipeline.png)

`run_all.py` starts the scripts in this order. Each step writes to `outputs/`; later steps read from there.

![Protocol](outputs/figures/protocol.png)

Which cows and which dates the fair protocol (step 4) uses.

Images and cows per period, for the 50 never-trained cows. The second column is the same in every split; which cows are known or unknown changes, so the
other three show the first of the 500 splits:

| Period | All 50 cows | Known: 26 registered cows | Unknown: 8 to choose | Unknown: 16 to test |
|---|---|---|---|---|
| Up to 16 Feb | 871 images, 45 cows | 502 images, 26 cows | 163 images, 8 cows | 206 images, 11 cows |
| Gap, 17 to 20 Feb | 263 images, 41 cows | 144 images, 24 cows | 62 images, 8 cows | 57 images, 9 cows |
| 21 to 29 Feb | 772 images, 45 cows | 484 images, 26 cows | 144 images, 8 cows | 144 images, 11 cows |
| From 1 March | 450 images, 48 cows | 259 images, 25 cows | 89 images, 8 cows | 102 images, 15 cows |
| Total | 2356 images, 50 cows | 1389 images | 458 images | 509 images |

| Used in the first split | Known | Unknown |
|---|---|---|
| Registration | 252 images, 26 cows | 0 |
| Choosing the threshold | 450 images, 26 cows | 189 images, 8 cows |
| Test | 259 images, 25 cows | 244 images, 16 cows |

A cow can have no image in a period, so the number of cows differs. Fewer images are used than exist: at most 10 per cow for registration and 30 per cow in the other parts. The gap costs 263 images (11%).
Unknown cows are never registered, so their images come from both later periods. Source: `image_counts` in `outputs/step3_protocol.json`.

## Results

| Measure (herd of 26 never-trained cows, 5% strangers) | Vendor threshold 0.28 | Our threshold 0.60 |
|---|---|---|
| Stranger logged as a registered cow | 96.2% (86.2-99.6%) | 5.9% (3.3-9.7%) |
| Silent error: passage logged as the wrong cow | 7.9% (5.3-11.2%) | 1.3% (0.4-2.7%) |
| Sent to a person ("unknown") | 0.2% | 22.8% (16.6-29.1%) |
| Logged correctly without help | not reported | 75.9% (69.4-82.2%) |

Vendor column: 2.5-97.5% range over 500 random animal-level splits. Our column: cow-level bootstrap (2,000 resamples), because
images of one cow are not independent. Source: `outputs/step3_protocol.json`.

### Why the vendor's numbers do not describe the farm

`vendor/prepare_data.py` line 27 splits **images**, not animals, so all 94 test cows are also in training, and 61.6% of test
images have the same cow in the same video in the training set. The 0.28 threshold was chosen on that test set, which holds
no unregistered animal. Of 13 claims: 4 supported, 6 true as numbers but misleading as conclusions, 1 contradicted
("test animals are never seen"), 2 cannot be checked with the data provided (outdoor lighting, 500-cow herds).

### Registered cows and strangers overlap, and 0.28 sits inside the strangers

![Score separation](outputs/figures/score_separation.png)

Best cosine similarity to the registered herd, for registered cows (orange) and strangers (blue), on 50 cows the model never
trained on. The vendor's 0.28 (red) lies in the bulk of the stranger scores, so almost every stranger is accepted.

### Confusion matrix, stage by stage

`src/evaluation_pipeline.py` scores the same known / unknown decision in three stages. Known = registered in the gallery.

| Confusion matrix | Threshold | Known accuracy | Unknown accuracy | Final score | Silent error |
|---|---|---|---|---|---|
| 1. Vendor test: the 94 trained cows, new images | 0.28 | 99.7% | not tested | none | none |
| 2. Same gallery, 51 never-trained ids added as unknown | 0.28 | 99.7% | 0.0% | 49.8% | 5.3% |
| 3. Fair protocol, choosing images | 0.28 | 98.0% | 5.8% | 51.9% | 6.6% |
| 3. Fair protocol, choosing images | 0.40 | 97.7% | 42.0% | 69.8% | 4.6% |
| 3. Fair protocol, choosing images | 0.60 | 81.5% | 95.0% | 88.3% | 0.9% |
| 3. Fair protocol, choosing images | 0.70 | 51.5% | 99.3% | 75.4% | 0.0% |
| **3. Fair protocol, final test, before** | 0.28 | 96.5% | 4.8% | **50.7%** | 8.0% |
| **3. Fair protocol, final test, after** | chosen per split (median 0.60) | 79.9% | 94.1% | **87.0%** | 1.3% |

Known accuracy = registered cow logged under its own id. Unknown accuracy = stranger called "unknown".
Final score (balanced accuracy) = their mean; it is written under every matrix. It does not choose the threshold, because it counts
a wrong name and a check by a person as equally bad. The 1% limit on silent error chooses it.
Of the four examples 0.60 has the highest score. Over all thresholds the highest is 0.56 (89.6%), but its silent error is 1.6%, above the limit.
These rows pool all images, so silent error before the change is 8.0% here and 7.9% as the median split in the results table.

![Stage 1: the vendor test has no unknown cow](outputs/figures/eval_1_vendor_test.png)

![Stage 2 confusion matrix](outputs/figures/eval_2_unseen_cows.png)

Stage 2: the vendor's own setup never says "unknown". All 2,376 images of the 51 new ids are accepted as registered cows.

![Before and after](outputs/figures/eval_3_before_after.png)

Stage 3: false positives fall from 95.2% to 5.9%; the price is that 19.0% of registered-cow images go to a person. These cells
pool all images of the 500 splits; the 96.2% in the results table is the median split.

![Four thresholds](outputs/figures/eval_3a_four_thresholds.png)

Four example thresholds on the calibration part. 0.28 and 0.40 miss the 1% silent-error target; 0.70 meets it but sends half
of the passages to a person; 0.60 meets it there (0.9%) with far less review. The protocol itself tries 80 thresholds, never on the test part.

![ROC curve at four thresholds](outputs/figures/roc_four_thresholds.png)

The same four thresholds on the ROC curve (`src/roc_curve.py`). The curve is the same in every panel, only the point moves: a higher
threshold accepts fewer strangers (left) and fewer known cows (down). AUC is 0.962 on the images used to choose the threshold and 0.965
on the test images. The curve shows the options; the threshold is chosen with the 1% limit on silent error. The equal-error point, the
vendor's way to choose, would be 0.56 here with a silent error of 1.6%.

Plain accuracy is not used to choose: with 5% strangers it favours the vendor threshold (92.0% vs 80.6%), because strangers are
rare and a check by a person counts the same as a wrong name. Source: `outputs/evaluation_pipeline.json`.

### The 13 cows with few images

![Cows with few images](outputs/figures/few_image_cows.png)

The first version of the protocol left these cows out. Now all 50 never-trained cows are used: five of the 13 have enough images to be
registered and to choose the threshold, the other eight are strangers in the test. The rule changed after the first results, so both are shown:

| | Registered / strangers to choose / to test | Threshold | Silent error | Sent to a person | Stranger accepted |
|---|---|---|---|---|---|
| First version, 37 cows | 21 / 8 / 8 | 0.59 | 0.9% (0.4-1.5%) | 20.5% | 7.2% |
| Now, 50 cows | 26 / 8 / 16 | 0.60 | 1.3% (0.4-2.7%) | 22.8% | 5.9% |

Silent error is higher because the herd is bigger and cow_009 is now in it: cow_060 logged as cow_009 is 48% of all wrong names.

![cow_060 and cow_009](outputs/figures/pair_cow_060_cow_009.png)

They are two different cows. On 2 March the image of cow_060 is cut and turned, so its left patch touches the edge as it does on cow_009.

### Silent error: what it is and how it is calculated

A passage logged under a wrong name. The system accepted it, so no person checks it and nobody notices. There are two types:

1. a known cow is accepted under the name of another known cow (for example cow_060 logged as cow_009);
2. a stranger is accepted under the name of a known cow.

A cow sent to a person is not a silent error, because somebody sees it.

    silent error = share of known cows at the gate x share of known-cow images logged under a wrong name
                 + share of strangers at the gate  x share of stranger images accepted

                 = 0.95 x 1.1% + 0.05 x 5.9% = 1.3%

![Final test confusion matrix](outputs/figures/eval_3_final_test.png)

Where each number comes from (final test images):

- **1.1%**: of every 100 images of known cows, about 80 are accepted under the right name, about 1 under another cow's name and about 19
  go to a person. The green cell shows 81.0% because it counts all accepted images: 79.9% right name + 1.1% wrong name.
- **5.9%**: the red cell. Of every 100 images of strangers, about 6 are accepted and about 94 go to a person.
- **0.95 and 0.05**: not from the matrix. We assume that of 100 cows at the gate, 95 are known and 5 are strangers.

The four-threshold figure shows 0.9% at 0.60 because it uses the images that choose the threshold. The final result is 1.3%.

The two error shares are measured on the test images. The 5% of strangers is an assumption. The weights are this share and not the number
of images, so having more known than stranger images does not change the result. Code: `curves()` in `src/protocol.py`.

### Choosing the threshold

![Trade-off vs threshold](outputs/figures/threshold_tradeoff.png)

Raising the threshold lowers silent errors (red) and sends more passages to a person (blue). For each of 500 splits, the
smallest threshold with silent error at most 1% is picked on calibration cows and dates, then scored on different cows and
later dates. The median is 0.60 (range 0.51-0.65). The 1% target and the 5% stranger share are assumptions to agree with the farm.

### Bigger herd, more wrong matches

![Herd growth](outputs/figures/herd_growth.png)

At a fixed 0.60, silent error rises from 0.1% with 4 cows to 1.2% with 28 (measured). Grey points are a model extrapolation,
not a measurement: about 4% at 100 cows and 18% at 500. The vendor's "up to 500 cows" claim is not supported.

![Threshold rule](outputs/figures/tau_rule.png)

A threshold that grows with herd size, tau = 0.23 + 0.118·ln(N), keeps silent error near 1% for 4 to 20 cows on the test
window. On fully separate cows it gives 1.3-1.4%, so it is slightly optimistic. Above 20 cows it is not validated.

### Data problems, with image evidence

`fix_labels` in `src/load.py` corrects the first four rows in memory; the kit files are never changed, and the vendor audit keeps the ids
as delivered. The farm should confirm them. If the two pairs are different cows after all, the run without merging gives a threshold of 0.60,
silent error 1.3% and strangers accepted 5.2% (`sensitivity_without_merging` in `outputs/step3_protocol.json`).

| Affected ids | Problem | Data or model |
|---|---|---|
| cow_083 | Two different cows under one id: 51 and 56 images, similarity 0.09 across the groups. The second one gets the id cow_083b | Data |
| cow_081, cow_136 | Probable id switch on 2020-02-20: never seen on the same day, and 14 of 17 cow_081 images match cow_136 best. Merged into cow_136 | Data |
| cow_068, cow_115 | Probable duplicate identity: same coat pattern, cross-similarity 0.77 vs 0.74-0.81 within each. Merged into cow_068, which was in training, so cow_115 is no longer tested | Data |
| img_01714 (labelled cow_095) | Probably mislabelled: similarity 0.011 to its own label, 0.964 to cow_001. Moved to cow_001 | Data |
| cow_102, cow_139, cow_060, cow_009 and others | A few cows cause most errors; averages hide them | Model |

![The two cows stored as cow_083](outputs/figures/pair_cow_083_cow_083b.png)

The two cows that were stored as cow_083: different coat patterns, present on the same dates.

![cow_081 vs cow_136](outputs/figures/pair_cow_081_cow_136.png)

cow_081 (top) and cow_136 (bottom), sorted by date: the same body pattern under two ids on consecutive date ranges.

![cow_068 vs cow_115](outputs/figures/pair_cow_068_cow_115.png)

cow_068 (top) and cow_115 (bottom): the same large patch, small patch and dot. The two ids never share a day or a video.

![img_01714](outputs/figures/mislabel_img_01714.png)

img_01714 next to other cow_095 images and cow_001 images. The two cows look alike to the eye; the evidence is the embedding similarity.

![Per-cow accuracy and lighting](outputs/figures/per_cow_lighting.png)

Left: share of each cow's passages logged correctly without help at 0.60 (mean 79%, worst cow 33%). Right: darker images do
worse (73% vs 90%), but the intervals overlap and brightness is mixed up with cow and day, so this is a hint, not a finding.

![Multi-cow video](outputs/figures/video_vid_0926.png)

839 videos hold more than one animal. They are multi-cow clips, not label errors: different cows in one video have median
similarity 0.002, the same cow 0.897.

## Run everything with one command
    uv sync
    $env:KIT="D:\path\to\CVCY-DBG2"      # folder with data/, embeddings/, vendor/   (Linux/Mac: export KIT=...)
    uv run python src\check_env.py     # optional: checks Python, packages and the KIT folder, prints clear errors
    uv run python run_all.py

Windows shortcut (setup check + full run + tests):  `.\run_all.ps1 -Kit "D:\path\to\CVCY-DBG2"`

The command runs the scripts below in order (five `pair_grid.py` image grids included) and then builds the report. Seeds are
fixed, so every number reproduces (re-running changes no value in outputs/*.json). Run time: about 1-4 minutes depending on the machine.
The run needs `data/` (metadata, and the images for brightness and figures), `embeddings/` and `vendor/splits.csv`, not only `embeddings/`.

## Tests
    uv sync                      # installs pytest and pypdf (dev group)
    uv run pytest -q             # 49 tests: metric definitions, evaluation pipeline, embedding alignment, leakage, threshold logic, report numbers, score_new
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
    uv run python src\pair_grid.py cow_068 cow_115 6      # also: cow_081 cow_136 6, cow_068 cow_017 6, cow_083 cow_083b 6, cow_060 cow_009 6
    uv run python src\run_protocol.py
    uv run python src\evaluation_pipeline.py
    uv run python src\roc_curve.py
    uv run python src\robustness.py
    uv run python src\extra_cows.py
    uv run python src\herd_growth.py
    uv run python src\per_cow_lighting.py
    uv run python src\tau_rule.py
    uv run python report\build_report.py     # reportlab is already a dependency (pyproject.toml)
Linux/Mac alternative: `KIT=/path/to/CVCY-DBG2 python3 run_all.py` (`bash run_all.sh` calls the same `run_all.py`).

## Train our own embedder
Folder `embedder/`. The vendor's code is not used. A pretrained network is fine-tuned on the cow images with a supervised contrastive loss.

| Group | Cows | Images | Used for |
|---|---|---|---|
| train | 94 | 4,395 | learning |
| validation | the same 94, in 3 folds | 4,395 | checking the settings: each of 3 trainings learns from two folds and is scored on the third |
| test | 50 | 2,356 | the comparison with the vendor only (the same never-trained cows and protocol as the audit) |

Half of the batches hold cows that look alike to the network (hard negative mining): after each epoch the 8 closest cows of every cow are
listed, and cows are drawn together with their look-alikes. The network then has to learn the small differences between them.

| File | What it does |
|---|---|
| `config.yaml` | all training settings; change them here (`config.py` reads it) |
| `dataset.py` | split by cow, loads the images |
| `model.py` | network, loss, random image changes, embedding |
| `train.py` | trains on the 94 cows, optional live charts on Weights & Biases |
| `validate.py` | 3 trainings, each scored on cows it did not see; use it to compare settings |
| `test_embedder.py` | final test on the 50 test cows, next to the vendor's numbers |

Training needs a GPU and its own environment (PowerShell):

    uv venv embedder\.venv --python 3.12
    uv pip install --python embedder\.venv -r embedder\requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
    embedder\.venv\Scripts\python.exe embedder\dataset.py                     # prints the split
    embedder\.venv\Scripts\wandb.exe login                                    # optional, once
    embedder\.venv\Scripts\python.exe embedder\validate.py                    # 3 trainings, about 20 minutes
    embedder\.venv\Scripts\python.exe embedder\train.py --wandb               # the final training, about 7 minutes
    embedder\.venv\Scripts\python.exe embedder\test_embedder.py                 # final test on the 50 cows

    uv run python src\pair_grid.py cow_013 cow_076 6                          # the two cows our model confuses most
    uv run python report\build_report.py                                      # appendix A19 and A20

### Trained model
[Download dinov2.pt from Google Drive](https://drive.google.com/file/d/1tGfUp3xyWGatJl-NyoXRV_BN9KtAcaVp/view?usp=sharing) (87 MB, too large to keep in this repository).
Put it in `embedder/weights/dinov2.pt`; then `test_embedder.py` gives the results below without training.
A new training gives slightly different numbers, because the GPU does not repeat its calculations exactly.

### Result on the 50 test cows

| Measure (95% CI) | Vendor's model | Our model (DINOv2) |
|---|---|---|
| Threshold (median of 500 splits) | 0.60 | 0.81 |
| Final score (balanced accuracy) | 87.0% | 89.6% |
| Sent to a person | 22.8% (16.6-29.1%) | 9.8% (4.8-17.7%) |
| Logged correctly without help | 75.9% (69.4-82.2%) | 88.2% (78.3-94.4%) |
| Stranger accepted | 5.9% (3.3-9.7%) | 13.6% (8.5-20.0%) |
| Known cow, wrong name | 1.1% (0.2-2.4%) | 1.4% (0.0-3.6%) |
| Silent error | 1.3% (0.4-2.7%) | 2.0% (0.6-4.1%) |

![Vendor's model and our model](outputs/figures/embedder_vs_vendor.png)

A trade-off: far fewer passages go to a person, but more strangers are accepted and the silent error is above the 1% target and above the
vendor's. With more strangers than the assumed 5% this gets worse. The intervals overlap and this is one training run, so we do not claim that
our model is better. Each model has its own scale of similarity, so the thresholds cannot be compared.

The test was used twice: an earlier version (`look_alike: 0`, trained on 74 cows) was tested on the same 50 cows. It had a final score of 89.1%, a
silent error of 2.1% and accepted 7.7% of the strangers (`outputs/embedder/earlier_version.json`). The change was chosen on the validation folds.

![cow_013 and cow_076](outputs/figures/pair_cow_013_cow_076.png)

48% of our wrong names are cow_013 (top) logged as cow_076 (bottom). They are two different cows: cow_013 has a large second white patch, and both are present on 8 of the same days.

![Training](outputs/figures/embedder_training.png)

Left: the loss cannot go below ln(3) = 1.10. Right: the validation score is 89.7% on average (88.1% with random batches only). Source: `outputs/embedder/`.

## New data (hidden check, or data given in the follow-up session)
Needs only `data/metadata.csv` and `embeddings/` (no vendor files, no images). Time windows are taken from the new data's own dates.

    $env:KIT="D:\path\to\NEW_KIT"
    uv run python src\score_new.py                              # automatic split: registered herd / strangers by animal, threshold 0.60
    uv run python src\score_new.py --gallery g.csv --probes p.csv   # explicit registered herd and passages to score
    uv run python src\score_new.py --rule                       # threshold from the herd-size rule tau(N)
    uv run python src\score_new.py --tau 0.62                   # any threshold on the 0.01 grid
    uv run python src\score_new.py --target 0.005 --share 0.2   # changed requirement: re-choose tau on a calibration split, score on the rest

Output: `outputs/new_decisions.csv` (one decision per passage) and `outputs/new_summary.json` (farm numbers with a cow-level
bootstrap when labels are present).

## Files
| file | what it does |
|---|---|
| src/load.py | loads metadata, embeddings (checks row order) and the vendor split; corrects the wrong ids (`fix_labels`); clear errors if KIT is wrong; `final_tau()` reads the chosen threshold from outputs |
| src/check_env.py | environment and input check (no files written) |
| src/audit_vendor.py | reproduces vendor numbers; measures leakage; counts never-trained animals |
| src/open_set_preview.py | first look at unregistered animals vs herd size |
| src/pair_grid.py | image grids for suspected duplicate ids |
| src/check_081_136.py | numeric evidence of an id switch |
| src/protocol.py | fair open-set protocol (library) |
| src/run_protocol.py | 500 random animal-level splits, threshold choice, uncertainty, figures |
| src/evaluation_pipeline.py | confusion matrix and accuracy in 3 stages: vendor test, 51 unseen ids added, fair protocol (four example thresholds, then before/after the change) |
| src/roc_curve.py | ROC curve of the known / unknown decision, with four example thresholds |
| src/check_videos.py | shows the 839 multi-animal videos are multi-cow clips (not label errors); same-cow-same-video leakage |
| src/check_mislabels.py | image-level label scan: 1 strong mislabel candidate (img_01714) |
| src/per_cow_lighting.py | per-cow accuracy table and brightness (lighting proxy) check, cow-level bootstrap |
| src/score_new.py | applies the threshold to new data (see "New data") |
| src/tau_rule.py | threshold rule tau(herd size): fit on calibration window, validate on test window + cow-disjoint cross-check; target and stranger share are parameters |
| src/robustness.py | repeats the protocol with 5 different time-window settings |
| src/extra_cows.py | the 13 cows with few images: their role, and the result without them |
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
* cow_081/cow_136, cow_068/cow_115 and img_01714 were only reported as suspicions. They are now corrected in `src/load.py`, so the 51
  never-trained ids are 50 cows and 37 are usable (cow_136 joins, cow_115 leaves). Threshold 0.58 -> 0.59, silent error 1.0% -> 0.9%,
  sent to a person 19.7% -> 20.5%, strangers accepted 7.6% -> 7.2%.
* 13 of the 50 cows were left out because they lack images in some period. All 50 are used now (see above). Threshold 0.59 -> 0.60, silent
  error 0.9% -> 1.3%, sent to a person 20.5% -> 22.8%, strangers accepted 7.2% -> 5.9%.
* Added `src/score_new.py` for new data, with time windows derived from the data instead of fixed 2020 dates.

## Limits
50 never-trained cows, one farm, two months, indoor images taken 12:00-15:xx only. The 5% stranger share and the 1% silent-error
target are assumptions. The model weights are not in the kit, so the model is audited through its embeddings only.
