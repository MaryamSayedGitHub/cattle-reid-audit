"""Builds report/audit_report.pdf (4 pages report + 1 page memo + appendix with large figures) from outputs/*.json and figures."""
import json, csv, pathlib
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image, PageBreak)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

R = pathlib.Path(__file__).resolve().parent.parent
O = R / "outputs"; F = O / "figures"
import matplotlib
FD = pathlib.Path(matplotlib.get_data_path()) / "fonts" / "ttf"   # DejaVu ships with matplotlib (works on Windows too)
pdfmetrics.registerFont(TTFont("DV", str(FD / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DVB", str(FD / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB")

p3 = json.load(open(O / "step3_protocol.json"))
p1 = json.load(open(O / "step1_vendor_audit.json"))
p4 = json.load(open(O / "step4_herd_growth.json"))
p6 = json.load(open(O / "step6_robustness.json"))
ev = json.load(open(O / "evaluation_pipeline.json"))
nm = p3["sensitivity_without_merging"]; bs = p3["main"]["animal_bootstrap"]; vd = p3["main"]["vendor_threshold_0_28_on_test"]
from decimal import Decimal, ROUND_HALF_UP
def r1(x):
    """x (a share) -> percent with 1 decimal, rounded half-up so the same value is always printed the same way."""
    return Decimal(str(round(100 * x, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
pct = lambda d, k="point": f"{r1(d[k])}%"
ci = lambda d: f"{r1(d['lo'])}-{r1(d['hi'])}%"

ss = getSampleStyleSheet()
B = ParagraphStyle("B", parent=ss["Normal"], fontName="DV", fontSize=8.2, leading=10.4)
S = ParagraphStyle("S", parent=B, fontSize=7.2, leading=8.9)
H1 = ParagraphStyle("H1", parent=B, fontName="DVB", fontSize=12, leading=15, spaceAfter=3, spaceBefore=4)
H2 = ParagraphStyle("H2", parent=B, fontName="DVB", fontSize=9.2, leading=11.5, spaceBefore=5, spaceAfter=2)
T = ParagraphStyle("T", parent=B, fontName="DVB", fontSize=15, leading=18)
MB = ParagraphStyle("MB", parent=B, fontSize=10, leading=13.4, spaceAfter=4)
MH = ParagraphStyle("MH", parent=B, fontName="DVB", fontSize=11.5, leading=14, spaceBefore=7, spaceAfter=2)

def tbl(rows, widths, fs=7.2, head=True):
    st = ParagraphStyle("c", parent=B, fontSize=fs, leading=fs+1.9)
    data = [[Paragraph(str(c), st) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if head else 0)
    sty = [("GRID", (0,0), (-1,-1), 0.3, colors.grey), ("VALIGN", (0,0), (-1,-1), "TOP"),
           ("TOPPADDING", (0,0), (-1,-1), 1.5), ("BOTTOMPADDING", (0,0), (-1,-1), 1.5)]
    if head: sty.append(("BACKGROUND", (0,0), (-1,0), colors.HexColor("#e6e6e6")))
    t.setStyle(TableStyle(sty)); return t

def img(name, w):
    from PIL import Image as PI
    iw, ih = PI.open(F / name).size
    return Image(str(F / name), width=w, height=w * ih / iw)

st = []
# ---------------- PAGE 1 ----------------
st += [Paragraph("Independent audit of the HerdID cattle re-identification report", T),
       Paragraph("Auditor report (pages 1-4), memo for the farm manager (page 5), appendix with the pipeline and large figures (from page 6). Every number comes from "
                 "<font name='DVB'>python run_all.py</font> (see README); seeds are fixed.", S),
       Paragraph("1. Verdict in one paragraph", H1),
       Paragraph(
        "The vendor's 99.7% is arithmetically correct but does not describe farm use. Their test set holds the same 94 cows as "
        "training (94/94), 61.6% of test images show the same cow in the same video as a training image, and the 0.28 threshold "
        "was picked on the test set. No unregistered animal is ever tested. Measured the way a farm would use it (cows the model "
        f"never trained on, enrolled 5+ days earlier, strangers present), the vendor's 0.28 threshold logs a stranger as a "
        f"registered cow <b>{100*vd['false_accept']['median']:.0f}%</b> of the time. The model itself is reasonable: "
        f"with a threshold of 0.60 the silent wrong-cow rate falls to <b>{pct(bs['silent'])}</b> of passages ({ci(bs['silent'])}), "
        f"at the price of about <b>{pct(bs['review'])}</b> of passages sent to a person. <b>Recommendation: conditional go</b> "
        "as a decision-support tool with human review, not as an unattended system.", B),
       Paragraph("2. Claim audit (13 claims, full evidence in claims.csv)", H1)]
rows = [["#", "Vendor claim", "Verdict", "Key evidence"]]
cl = list(csv.DictReader(open(O / "claims.csv", encoding="utf-8")))
short = {
 0: ("Supported (capability); breed not checkable", "embed.py: one image -> one 256-d embedding, no tag input. Breed absent from metadata."),
 1: ("Number supported / contradicted as evidence for new cows", "Re-run rank-1 = 0.997, but gallery = train images of the same 94 cows. Fair protocol: rank-1 among registered 97.3% (93.9-99.5%), median best-match similarity ~0.70 vs 0.94."),
 2: ("Number supported / misleading", "EER 0.0017 reproduced (2,533 genuine / 212,963 impostor pairs), but test-vs-test of seen animals, no strangers, threshold set on test."),
 3: ("Contradicted", "prepare_data.py line 27 splits images, docstring says animals. 94/94 test cows in train; 27/27 dates shared; 61.6% same cow+video in train."),
 4: ("Supported", "splits.csv: 3,061 train images, 94 animals."),
 5: ("Supported (counts)", "657 test images / 94 animals, but the same 94 as training."),
 6: ("Supported", "model.py, config.yaml: ResNet-50, ArcFace, 256-d, L2-norm, cosine."),
 7: ("Arithmetic supported / contradicted as operating point", f"0.28 = rounded test-set EER point. Strangers accepted {100*vd['false_accept']['median']:.0f}% ({ci({'lo':vd['false_accept']['lo'],'hi':vd['false_accept']['hi']})}); silent error {r1(vd['silent']['median'])}% at 5% strangers."),
 8: ("True for seen-cow pairs; contradicted for the gate system", f"Pair FPR at 0.28 recomputed = {100*p1['reproduced']['pair_fpr_at_0_28']:.3f}%, so <2% holds for pairs of seen cows. With strangers: silent error {pct(vd['silent'], 'median')} of passages ({ci(vd['silent'])}), grows with herd size."),
 9: ("Supported (partly)", "Rank-1 among registered: 89.0% with 1 enrolment image, 94.6% with 3, 95.7% with 5, 97.3% with 10. Identification is easy, rejecting strangers is hard."),
 10: ("Cannot be checked (outdoor); weak hint dim images do worse", "All images indoor, 12:00-15:xx, no metadata. Brightness proxy: correct auto-log 73% (65-81) darkest third vs 90% (80-97) brightest; overlapping CIs."),
 11: ("Cannot be checked (evidence against)", "Only 145 ids, 50 cows new to the model. Measured 4-28 cows: silent error 0.1% -> 1.2% at fixed 0.60. Model-only extrapolation: 4.1% at 100, 18% at 500."),
 12: ("Supported literally / leaky", "Train/val/test share the same 94 cows, so validation rank-1 0.994 (train_log.csv) is closed-set. train.py uses no test data."),
}
for i, c in enumerate(cl):
    v, e = short[i]
    rows.append([i+1, c["claim"][:95] + ("..." if len(c["claim"]) > 95 else ""), v, e])
st.append(tbl(rows, [0.6*cm, 5.0*cm, 3.2*cm, 8.7*cm], fs=6.6))
st.append(Spacer(1, 3))
st.append(Paragraph("Tally of 13: 4 supported as stated (rows 1, 5, 6, 7); 6 mixed, where the number is real but the conclusion is not (rows 2, 3, 8, 9, 10, 13); "
                    "1 contradicted (row 4); 2 cannot be checked (rows 11, 12). Row 9's '<2% false matches' is true for pairs of seen cows and false for the gate. "
                    "model.pt is not in the kit, so we also cannot prove that the provided embeddings came from these weights "
                    "(stated as a limit, not as a finding).", S))
st += [Paragraph("What the vendor's test did not show", H2),
       Table([[img("eval_1_vendor_test.png", 6.3*cm), img("eval_2_unseen_cows.png", 6.3*cm)]]),
       Paragraph("Left: the vendor's own test has no unknown cow, so rejection was never measured. Right: the same gallery and threshold with the "
                 "51 never-trained ids added. Every one of their images is accepted as a registered cow.", S)]
st.append(PageBreak())

# ---------------- PAGE 2 ----------------
st += [Paragraph("3. Evaluation design and why", H1)]
rows = [["Design choice", "Why (what it prevents)"],
 ["Only never-trained animals (51 ids = 50 cows after label fixes), all of them used", "The model cannot have memorised them. Vendor's test used 94/94 trained cows."],
 ["Split by cow, not by image, into registered herd (26) / calibration strangers (8) / test strangers (16)", "Threshold is chosen on one set of cows and judged on different cows, so it is not tuned on what it is scored on. 8 of the 16 test strangers are cows with too few images to be registered (A17)."],
 ["Enrol with images up to 2020-02-16, test from 2020-02-21 (>= 5 days gap), 10 enrolment images", "A farm registers once and tests days later. A video never spans two days (checked: 0 videos), so there is no shared video between gallery and probe."],
 ["Open-set scoring: best match among the herd; accept if similarity >= tau", "Reports the three outcomes a farm cares about: correct auto-log, sent to a person, silent wrong-cow log."],
 ["Silent error = wrong registered cow + stranger accepted, assuming 5% of passages are strangers", "One headline harm number. The 5% share is an assumption, not from data (sensitivity: 10% strangers gives tau 0.61 and 29% sent to a person)."],
 ["500 random animal-level splits, seed fixed; 95% band across splits", "Removes dependence on one lucky split."],
 ["Cow-level bootstrap for confidence intervals", "Resampling images would give falsely narrow intervals, because images of one cow are correlated."],
 ["cow_081 merged into cow_136, cow_115 into cow_068 (load.py)", f"Same coat, one cow under two ids. cow_068 was in training, so cow_115 is not new to the model and leaves the test. If the farm says they are different cows: without merging tau is {nm['tau_per_draw']['median']:.2f}, silent error {pct(nm['animal_bootstrap']['silent'])}, strangers accepted {pct(nm['animal_bootstrap']['false_accept'])}."],
 ["cow_083 split into two ids (load.py)", "Two different cows were stored under one id. Split before scoring; the vendor audit in section 2 keeps the ids as delivered."]]
st.append(tbl(rows, [6.4*cm, 11.1*cm], fs=7))
st += [Paragraph("Results at the chosen threshold (50 never-trained cows, herd of 26, 95% CI)", H2)]
rows = [["Measure", "Vendor tau 0.28", "Our tau 0.60"],
 ["Stranger logged as a registered cow", f"{100*vd['false_accept']['median']:.0f}% ({ci(vd['false_accept'])})", f"{pct(bs['false_accept'])} ({ci(bs['false_accept'])})"],
 ["Silent wrong-cow log (% of passages, 5% strangers)", f"{r1(vd['silent']['median'])}% ({ci(vd['silent'])})", f"{pct(bs['silent'])} ({ci(bs['silent'])})"],
 ["Sent to a person", f"{r1(vd['review']['median'])}%", f"{pct(bs['review'])} ({ci(bs['review'])})"],
 ["Correct automatic log", "not reported", f"{pct(bs['auto_correct'])} ({ci(bs['auto_correct'])})"]]
st.append(tbl(rows, [7.5*cm, 5*cm, 5*cm], fs=7.2))
st.append(Paragraph("Vendor-threshold intervals are the 2.5-97.5% range across the 500 random splits; our-threshold intervals are the cow-level bootstrap.", S))
st += [Paragraph("Stability: five different time-window settings (robustness.py)", H2)]
rows = [["Setting", "Herd", "Median tau", "Silent error (95% CI)", "To a person", "Stranger accepted"]]
for k, v in p6.items():
    rows.append([k, v["herd"], f"{v['tau_median']:.2f}", f"{pct(v['silent'])} ({ci(v['silent'])})", pct(v["review"]), pct(v["false_accept"])])
st.append(tbl(rows, [3.6*cm, 1.3*cm, 2.2*cm, 4.4*cm, 2.8*cm, 3.2*cm], fs=7))
st.append(Paragraph("Silent error stays at 1.0-1.5% in every setting, so the result is not fragile to the window. "
                    "The 1% target is slightly missed. The tau median moves 0.54-0.61 with herd size and window.", S))
acc = lambda k, m: "not tested" if ev[k]["accuracy"][m] is None else f"{r1(ev[k]['accuracy'][m])}%"
st += [Paragraph("Confusion matrix of the known / unknown decision, stage by stage (evaluation_pipeline.py)", H2)]
rows = [["Stage", "Threshold", "Known accuracy", "Unknown accuracy", "Final score"]]
for k, name, tau in (("stage1_vendor_test_0.28", "1. Vendor test: the 94 trained cows, new images", "0.28"),
                     ("stage2_plus_51_unseen_0.28", "2. Same gallery, 51 never-trained ids added as unknown", "0.28"),
                     ("stage3_fair_before_0.28", "3. Fair protocol, before", "0.28"),
                     ("stage3_fair_after_chosen", "3. Fair protocol, after", "chosen per draw (median 0.60)")):
    rows.append([name, tau, acc(k, "known"), acc(k, "unknown"), acc(k, "balanced")])
st.append(tbl(rows, [7.0*cm, 3.7*cm, 2.3*cm, 2.5*cm, 2.0*cm], fs=7))
note = Paragraph("Known accuracy = registered cow logged under its own id; unknown accuracy = stranger called unknown; final score (balanced accuracy) = their mean. "
                    "Cells pool all images of the 500 draws, so strangers accepted at 0.28 is "
                    f"{r1(ev['stage3_fair_before_0.28']['row_rates']['FP'])}% here and {r1(vd['false_accept']['median'])}% as the median draw above. "
                    f"Plain accuracy at 5% strangers would favour the vendor threshold ({acc('stage3_fair_before_0.28', 'farm_mix')} vs {acc('stage3_fair_after_chosen', 'farm_mix')}): "
                    "strangers are rare and a check by a person counts the same as a wrong name. That is why we choose on silent error, not accuracy. "
                    "Right: four example thresholds on the calibration part (the protocol tries 80).", S)
two = Table([[[img("eval_3_before_after.png", 7.6*cm), Spacer(1, 4), note], img("eval_3a_four_thresholds.png", 6.1*cm)]], colWidths=[9.2*cm, 8.3*cm])
two.setStyle(TableStyle([("VALIGN", (0,0), (-1,-1), "TOP"), ("LEFTPADDING", (0,0), (-1,-1), 1), ("RIGHTPADDING", (0,0), (-1,-1), 3)]))
st.append(two)
st.append(PageBreak())

# ---------------- PAGE 3 ----------------
st += [Paragraph("4. Data inspection (full list in data_issues.csv)", H1)]
rows = [["Affected ids", "Issue", "Evidence", "Data or model?"],
 ["cow_081, cow_136", "Probable id switch on 2020-02-20", "136 seen only 02-10..02-19, 081 only 02-21..03-06, never the same day. 14 of 17 probes of 081 have 136 as best match (mean sim 0.437 vs 0.017 for others). Merged into cow_136.", "Data (needs farm confirmation)"],
 ["cow_083", "Two different cows under one id", "107 images form two groups (51 and 56) with different coat patterns. Similarity 0.57 / 0.63 within, 0.09 across; 13 shared dates. We gave the second group its own id (cow_083b).", "Data (needs farm confirmation)"],
 ["cow_068, cow_115", "Probable duplicate identity (one cow, two ids)", "Same white-patch pattern in sampled frames. Cross sim 0.773 vs within 0.809 / 0.741. The closest other id of all 20 cow_115 images is cow_068. No shared day or video. Merged into cow_068, a trained cow, so it is no longer tested.", "Data (needs farm confirmation)"],
 ["img_01714 (label cow_095)", "Probably mislabelled image", "Similarity to its 70 sibling images median 0.006; to cow_001 images median 0.920. 1 of 6,750 images passes the strong test. Moved to cow_001. Both cows were in training, so no effect on our numbers.", "Data"],
 ["13 animals: cow_006, 037, 056, 066, 117, 119, 133 (7 dropped by vendor, min_images=10) and 009, 047, 050, 051, 088, 108", "Too few images in at least one period", "Five can still be registered and are used like any other cow. The other eight are strangers in the test. Nothing is left out (appendix A17).", "Data coverage"],
 ["cow_076, 055, 013 (+ pairs 076/017, 055/140, 013/140)", "Unstable appearance, not a label error", "68 images fit another cow better than their own label; 27 sit in the two duplicate pairs above. The other 41 come mostly from cows with low within-cow similarity (cow_076 0.38, cow_055 0.46).", "Model failure"],
 ["839 of 2,492 videos with 2+ animals", "Checked and found sound", "See 'What did not work' (a) below.", "No issue"],
 ["Exact duplicate files", "None", "0 duplicate image files.", "No issue"]]
st.append(tbl(rows, [3.7*cm, 3.3*cm, 7.5*cm, 3.0*cm], fs=6.8))
st.append(Spacer(1, 3))
im = Table([[img("pair_cow_083_cow_083b.png", 6.0*cm), img("pair_cow_081_cow_136.png", 6.0*cm)], [img("mislabel_img_01714.png", 3.8*cm), ""]])
st.append(im)
st.append(Paragraph("Top left: the two cows stored as cow_083 (different patterns). Top right: cow_081 vs cow_136 (same body pattern, consecutive date ranges). Bottom: img_01714 labelled cow_095. "
                    "More in outputs/figures.", S))
st += [Paragraph("Leakage in the vendor split (measured)", H2),
       Paragraph("94/94 test animals appear in train; 27/27 test dates appear in train; 385 of 544 test videos also appear in train; "
                 "61.6% of test images have the same cow in the same video in train; and 2.7% of genuine verification pairs come from the same video. "
                 "Of 145 ids, 51 were never in training. With the vendor's own 0.28 threshold, all 2,376 probes of those 51 ids were accepted as some registered cow "
                 "(rate 1.0 in the closed first look), which is why the vendor threshold is not usable.", B)]
pcl = json.load(open(O / "step8_per_cow_lighting.json"))
bb = pcl["by_brightness"]; pcw = pcl["per_cow"]
st += [Paragraph("Averages hide weak cows, and dim images are harder", H2),
       Paragraph(f"At tau 0.60 (herd 26, 200 draws, 42 cows) a registered cow is logged correctly without help {100*pcw['auto_ok_mean']:.0f}% of the time on average, "
                 f"but the worst cow only {100*pcw['auto_ok_min']:.0f}% and {100*pcw['share_below_70pct']:.0f}% of cows are below 70% (per_cow.csv). "
                 "Strangers are accepted unevenly: cow_060 58%, cow_009 41% and cow_090 32% of the time, because they look alike to the model (similarity between them 0.36-0.52, within one cow 0.67-0.76; not duplicate ids, see A18), against about 6% overall. "
                 "Lighting: all images are indoor and taken 12:00-15:xx, so the vendor's pasture claim cannot be tested. By brightness third, correct auto-log is "
                 f"{100*bb['low']['auto_ok']['point']:.0f}% ({100*bb['low']['auto_ok']['lo']:.0f}-{100*bb['low']['auto_ok']['hi']:.0f}) dark, {100*bb['mid']['auto_ok']['point']:.0f}% mid, "
                 f"{100*bb['high']['auto_ok']['point']:.0f}% ({100*bb['high']['auto_ok']['lo']:.0f}-{100*bb['high']['auto_ok']['hi']:.0f}) bright. "
                 "The intervals overlap and brightness is mixed up with which cow and day, so this is a hint to check on the farm, not a finding.", B)]
st += [Paragraph("What did not work / what we got wrong", H2),
       Paragraph("(a) We first flagged 839 multi-animal videos as a label problem. Different cows in one video have median similarity 0.002 (random pairs -0.009, none above 0.8) and the same cow 0.897: they are multi-cow clips, so we removed the issue (figures/video_vid_0926.png shows 6 distinct cows). "
                 "(b) Our first 'drop the suspected cows' check gave an empty set and the same number; it did not test anything, so we replaced it with a real merge. "
                 "(c) The vendor-style 73.8% 'test images with a video in train' is misleading because a video can hold several cows; the identity-level figure is 61.6%. "
                 "(d) Calibrating on only 8 strangers is noisy: tau ranged 0.51-0.65 across draws. A single fixed tau of 0.60 applied to all splits gave 1.13% silent error, below per-draw calibration (1.27%). "
                 "(e) We first called cow_083 a model failure because its images looked unlike each other. Looking at all 107 images showed two different cows. Splitting them moved silent error from 1.1% to 1.0% and left tau at 0.58. (f) At first we only reported cow_081/136, cow_068/115 and img_01714 as suspicions. We now correct them in load.py, which moved tau from 0.58 to 0.59. (g) We first left out 13 cows with few images. Using them moved tau to 0.60 and silent error from 0.9% to 1.3% (A17).", B)]
st.append(PageBreak())

# ---------------- PAGE 4 ----------------
st += [Paragraph("5. Threshold choice and what to expect", H1),
       Paragraph("<b>How tau = 0.60 was chosen.</b> For each of 500 random animal-level splits we picked the smallest threshold whose silent-error rate on 8 "
                 "calibration strangers plus the registered herd is at most 1% (assuming 5% strangers). The median of those thresholds is 0.60 (draw range 0.51-0.65). "
                 "It was then scored on a different set of 16 test strangers and on later-date images of the registered cows, so the number is not tuned on what it is scored on. "
                 "The 1% target is our assumption and must be agreed with the farm.", B),
       img("threshold_tradeoff.png", 7.6*cm)]
ft = p3["fixed_tau_table_herd20_mean_over_draws"]      # computed by run_protocol.py (mean test curves over 500 draws)
rows = [["Threshold (herd of 26)", "Silent error", "Sent to a person"]] + \
       [[f"{float(t):.2f}" + (" (chosen)" if abs(float(t) - p3["final_tau"]["median_of_draws"]) < 1e-9 else ""),
         f"{100*ft[t]['silent']:.2f}%", f"{r1(ft[t]['review'])}%"] for t in ("0.55", "0.6", "0.62", "0.7")]
st.append(tbl(rows, [5*cm, 3.5*cm, 3.5*cm], fs=7.2))
st.append(Paragraph("Fixed-tau runs over all splits; the 1.3% in section 3 is per-draw calibration, which is noisier. "
                    "At fixed 0.60 the separate herd-growth simulation gives 1.0% for 24 cows and 1.2% for 28, which agrees with this table.", S))
st += [Paragraph("Herd growth: more cows means more chances of a wrong match", H2),
       img("herd_growth.png", 11.2*cm)]
tau_f = p3["final_tau"]["median_of_draws"]
ex = p4["extrapolation_MODEL_ONLY"]["silent_at_fixed_tau"]; tn = p4["tau_needed_for_1pct_silent"]
share = lambda x: f"{r1(x)}%" if x < 0.1 else f"{100*x:.0f}%"
rows = [["Herd size", "4", "12", "20", "28", "50*", "100*", "200*", "500*"],
        [f"Silent error at fixed tau {tau_f}"] + [share(p4["measured"][str(n)]["silent"]["mean"]) for n in (4, 12, 20, 28)]
                                               + [share(ex[str(n)]["silent"]) for n in (50, 100, 200, 500)],
        ["Tau needed for 1% silent (in-sample, descriptive)"] + [f"{tn[str(n)]:.2f}" for n in (4, 12, 20, 28)] + ["higher"] * 4]
st.append(tbl(rows, [4.6*cm]+[1.6*cm]*8, fs=7))
st.append(Paragraph("*Model-only extrapolation assuming each registered cow is an independent chance of a look-alike. It is not a measurement; real herds may contain relatives or similar patterns. "
                    "Measured range is 4-28 cows. The 500-cow claim is therefore unsupported and probably false at a fixed threshold.", S))
t9 = json.load(open(O / "step9_tau_rule.json"))
rl = t9["rule"]; mv = t9["safety_margin_rule_target_0_5pct"]; v1 = t9["validation_on_test_window"]
cc1 = t9["cow_disjoint_crosscheck"]["silent_error"]; cc5 = mv["cow_disjoint_crosscheck"]
st += [Paragraph("A threshold rule instead of one number (tau_rule.py)", H2)]
rows = [["Herd size N", "4", "8", "12", "16", "20"],
        ["Rule tau = %.2f + %.3f*ln(N)" % (rl["a"], rl["b"])] + [f"{v1[str(n)]['tau_rule']:.2f}" for n in (4, 8, 12, 16, 20)],
        ["Silent error, rule (test window)"] + [f"{r1(v1[str(n)]['rule']['silent']['mean'])}%" for n in (4, 8, 12, 16, 20)],
        ["Sent to a person, rule"] + [f"{100*v1[str(n)]['rule']['review']['mean']:.0f}%" for n in (4, 8, 12, 16, 20)],
        ["Silent error, fixed 0.60"] + [f"{r1(v1[str(n)]['fixed']['silent']['mean'])}%" for n in (4, 8, 12, 16, 20)],
        ["Sent to a person, fixed 0.60"] + [f"{100*v1[str(n)]['fixed']['review']['mean']:.0f}%" for n in (4, 8, 12, 16, 20)]]
st.append(tbl(rows, [5.4*cm]+[2.4*cm]*5, fs=7))
st.append(Paragraph(
    "Fitted on the calibration window only (early probes + 8 calibration strangers), scored on the later window with 16 different strangers (300 draws; ranges in step9_tau_rule.json). "
    f"Cow-disjoint cross-check (fit on 21 cows, score on the other 21; 20 splits; herds 4-10): silent error {r1(cc1['4']['rule']['mean'])}-{r1(cc1['10']['rule']['mean'])}%, so the rule is optimistic on unseen cows. "
    f"A 0.5%-target variant (tau = {mv['a']:.2f} + {mv['b']:.3f}*ln(N), added after seeing the cross-check, so a choice and not a blind test) gives "
    f"{r1(min(v['rule']['mean'] for v in cc5.values()))}-{r1(max(v['rule']['mean'] for v in cc5.values()))}% there, with {100*cc5['4']['review']['mean']:.0f}-{100*cc5['10']['review']['mean']:.0f}% of passages sent to a person. "
    f"Above 20 cows the rule is NOT validated (it would ask for {rl['extrapolated_NOT_VALIDATED']['28']:.2f} at 28, {rl['extrapolated_NOT_VALIDATED']['100']:.2f} at 100 cows, which would send most passages to a person).", S))
st += [Paragraph("Expectations and limits", H2),
       Paragraph("For a herd near 26: about 3 in 4 passages logged correctly without help, a little over 2 in 10 sent to a person, 1.3 in 100 logged as the wrong cow (cow-level 95% CI 0.4-2.7%; a single herd can range 0-3.9%). "
                 "Limits: 50 cows only, one farm, two months, the 5% stranger share and 1% target are assumptions, tau from 8 calibration cows is noisy, and a few cows are much worse than the average. "
                 "The weights (model.pt) are not in the kit, so we audit the model through its embeddings and cannot test the network itself (for example by perturbing images).", B)]
st.append(PageBreak())

# ---------------- PAGE 5: MEMO ----------------
st += [Paragraph("Memo for the farm manager", T),
       Paragraph("Subject: Can we pay for the HerdID cow-recognition system?", MB),
       Paragraph("Decision: GO, with conditions. Do not run it unattended.", MH),
       Paragraph("The vendor said the system is 99.7% right. That number came from a test that was too easy: it re-used cows and videos the system had already studied, "
                 "and it never included a cow that is not registered. When we tested it the way you would use it, with cows it had never studied, registered days earlier, "
                 "and strangers walking through, the vendor's settings were badly wrong: a stranger was accepted as one of your cows about 9 times out of 10.", MB),
       Paragraph("What the system can do, with the settings we recommend", MH),
       Paragraph("Out of every 100 cows through the gate: about 76 are recognised correctly by themselves, about 23 are sent to a person to check, "
                 "and about 1 is wrongly named as another cow without anyone noticing. Those are our best estimates for a herd of about 26 cows; "
                 "with only 50 cows tested, the 'wrong cow' figure could honestly be anywhere from about half a cow to almost 3 in 100.", MB),
       Paragraph("Conditions for going ahead", MH),
       Paragraph("1. Do not use the vendor's settings. Use our stricter setting and have staff check every 'unknown' flag. Plan for almost 1 in 4 passages needing a person.<br/>"
                 "2. Re-check the settings whenever the herd grows by about a quarter, or when you buy or sell animals. We provide a simple table of settings by herd size, tested up to 20 cows only. More cows means more chances of a look-alike: "
                 "at 100 cows our rough estimate is about 4 wrong names per 100 unless the settings are tightened further.<br/>"
                 "3. Do not buy on the vendor's '500 cows' claim. We tested up to 28 cows and the trend goes the wrong way. Ask the vendor to prove it on your herd.<br/>"
                 "4. Do not use it for anything where one wrong name is costly (medication, culling, milk withdrawal) without a second check.<br/>"
                 "5. Pay in stages: a trial period first, final payment after the trial numbers match what we describe here.", MB),
       Paragraph("Questions only you can answer", MH),
       Paragraph("Is one wrong name per 100 passages acceptable, or do you want fewer? (We assumed 1 in 100.) "
                 "Roughly what share of passages are strangers? (We assumed 5 in 100.) "
                 "Are cows 081 and 136, and cows 068 and 115, really the same animals under two ID numbers? Is cow 083 really two different animals? We assumed yes to all three. Please check your records.", MB),
       Paragraph("What to collect next", MH),
       Paragraph("1. A few weeks of passages from your own herd with a person confirming each cow, so we can test on your real animals and lighting.<br/>"
                 "2. Photos taken early morning, evening, wet and dirty conditions, and with two cows close together.<br/>"
                 "3. Records of every cow added, sold, or renumbered, with dates.<br/>"
                 "4. A note on when ID numbers were changed, so mix-ups can be separated from system errors.<br/>"
                 "5. At least 10 photos per new cow at registration, taken on different days.", MB)]

# ---------------- APPENDIX: large figures, each with a short plain explanation ----------------
import diagrams
main3 = p3["main"]; un = p1["unseen"]
diagrams.pipeline(F / "pipeline.png", tau_f)
diagrams.protocol(F / "protocol.png", un["actually_trained"] + un["truly_unseen"], un["actually_trained"], un["truly_unseen"], main3["n_pool"] + main3["n_test_only"],
                  main3["n_pool"], main3["herd_size"], p3["settings"]["cal_strangers"], p3["settings"]["test_strangers"] + main3["n_test_only"], p3["image_counts"]["all_cows"])
AB = ParagraphStyle("AB", parent=B, fontSize=9.4, leading=12.6, spaceAfter=3)
bf, af = ev["stage3_fair_before_0.28"], ev["stage3_fair_after_chosen"]; ex3 = ev["stage3a_calibration_examples"]
roc = json.load(open(O / "roc_curve.json"))
sh = p3["settings"]["stranger_share"]; fin = af["row_rates"]; bs4 = ev["best_final_score_on_calibration"]
ic = p3["image_counts"]; fs = ic["first_split"]; total = sum(v["images"] for v in ic["all_cows"].values())
nc = lambda v: f"{v['images']} images, {v['cows']} cows"
PERIODS = [("registration", "Up to 16 Feb"), ("gap", "Gap, 17 to 20 Feb"), ("choosing", "21 to 29 Feb"), ("test", "From 1 March")]
rr = lambda s, k: f"{r1(s['row_rates'][k])}%"
def score_row(name, s):
    a = s["accuracy"]
    tested = a["balanced"] is not None
    return [name, f"{r1(a['known'])}%"] + ([f"{r1(a['unknown'])}%", f"<b>{r1(a['balanced'])}%</b>", pct(s, "silent")] if tested else ["not tested", "none", "none"])
score_rows = [score_row(n, s) for n, s in (("Stage 1: vendor test, 0.28", ev["stage1_vendor_test_0.28"]), ("Stage 2: never-seen cows added, 0.28", ev["stage2_plus_51_unseen_0.28"]),
              *((f"Stage 3, choosing images, {t}", ex3[t]) for t in ex3), ("Stage 3, final test, before: 0.28", bf), (f"Stage 3, final test, after: ours ({tau_f:.2f})", af))]

def figure(title, name, width, see, mean):
    """Heading, large figure, what the figure shows, what to conclude from it."""
    return [Paragraph(title, H2), img(name, width * cm), Spacer(1, 3),
            Paragraph("<b>What you see:</b> " + see, AB), Paragraph("<b>What it means:</b> " + mean, AB)]

pages = [
 [figure("A1. The full pipeline: python run_all.py", "pipeline.png", 17.0,
         "the order in which run_all.py starts the scripts. The box gives the step and its scripts; the text says what it does.",
         "each step writes its results to outputs/ and later steps read them from there. The threshold is chosen once, in step 4. "
         "herd_growth, per_cow_lighting and tau_rule in step 6 read it from the file, so it is never typed by hand.")],
 [figure("A2. The fair protocol: which cows and which dates", "protocol.png", 17.0,
         f"how the {un['actually_trained'] + un['truly_unseen']} ids become the {main3['n_pool'] + main3['n_test_only']} cows we test on, how each split divides them into three groups, and which dates each part uses.",
         "the cows are new to the model, the test images are days later than the registration images, and the threshold is tested on strangers that were not used to choose it. "
         "The vendor's test had none of these three protections."),
  [Paragraph("How many images and cows", H2),
   tbl([["Period", "All 50 cows (same in every split)", "First split: known (26 registered cows)", "First split: unknown, to choose (8)", "First split: unknown, to test (16)"]] +
       [[name, nc(ic["all_cows"][k]), nc(fs["registered"][k]), nc(fs["strangers_to_choose"][k]), nc(fs["strangers_to_test"][k])] for k, name in PERIODS] +
       [["Total", f"{total} images, 50 cows"] + [f"{sum(v['images'] for v in fs[g].values())} images" for g in ("registered", "strangers_to_choose", "strangers_to_test")]], [3.6*cm, 3.6*cm, 3.6*cm, 3.4*cm, 3.3*cm], fs=7.6),
   Spacer(1, 5),
   tbl([["Used in the first split", "Known", "Unknown"]] +
       [[name, nc(fs["used"][k]["registered"]), nc(fs["used"][k]["strangers"])] for k, name in (("registration", "Registration"), ("choosing", "Choosing the threshold"), ("test", "Test"))],
       [6.4*cm, 3.6*cm, 3.6*cm], fs=7.6),
   Spacer(1, 3),
   Paragraph("Which cows are known or unknown changes in every split, so only the first column is fixed. A cow can have no image in a period, so the number of cows differs. Fewer images are used than exist: at most 10 per cow for registration "
             f"and 30 per cow in the other parts. The gap costs {ic['all_cows']['gap']['images']} of {total} images ({100*ic['all_cows']['gap']['images']/total:.0f}%). "
             "Unknown cows are never registered, so their images come from both later periods; the 8 cows with few images use all they have.", AB)]],
 [figure("A3. Stage 1: the vendor's own test", "eval_1_vendor_test.png", 11.0,
         "all 657 test images belong to cows the system knows, and all are accepted. The lower row is empty.",
         "99.7% only says that the system recognises cows it was trained on. Nobody checked what happens when a stranger walks in."),
  figure("A4. Stage 2: the same system meets cows it has never seen", "eval_2_unseen_cows.png", 11.0,
         "2,376 images of never-trained cows are added in the lower row. All of them are accepted as registered cows.",
         "at 0.28 the vendor's setup never answers 'unknown'. Accuracy on the unknown cows is 0%.")],
 [figure("A5. Stage 3: our protocol, before and after changing the threshold", "eval_3_before_after.png", 17.0,
         f"left is the vendor's 0.28, right is our threshold. Strangers accepted by mistake (red) fall from {rr(bf, 'FP')} to {rr(af, 'FP')}. "
         f"Registered cows sent to a person rise from {rr(bf, 'FN')} to {rr(af, 'FN')}.",
         "a stricter threshold stops most strangers, and the price is more checks by a person. We accept that price because a check is visible, while a wrong name is not."),
  figure("A6. Registered cows and strangers overlap", "score_separation.png", 15.0,
         "for every image, the similarity to its best match in the herd. Orange: registered cows. Blue: strangers. Red line: 0.28. Black line: 0.60.",
         "most strangers lie to the right of 0.28, so they pass. At 0.60 most of them are stopped, but the two groups overlap, so no threshold is perfect.")],
 [[Paragraph("A6b. Silent error: what it is and how we calculate it", H2),
   Paragraph("<b>What it is.</b> A silent error is a passage that is logged under a wrong name. The system accepted it, so no person checks it and nobody notices. "
             "A cow that is sent to a person is not a silent error, because somebody sees it and can correct it.", AB), Spacer(1, 4),
   tbl([["Who walks in", "Similarity", "What the system does", "Confusion matrix", "Silent error?"],
        ["Known cow", f"{tau_f:.2f} or more", "Logs the right name", "TP", "No"],
        ["Known cow", f"{tau_f:.2f} or more", "Logs the name of ANOTHER known cow", "TP (accepted, wrong name)", "<b>YES, type 1</b>"],
        ["Known cow", f"below {tau_f:.2f}", "Says unknown, a person checks", "FN", "No"],
        ["Stranger", f"{tau_f:.2f} or more", "Logs the name of a known cow", "FP", "<b>YES, type 2</b>"],
        ["Stranger", f"below {tau_f:.2f}", "Says unknown, a person checks", "TN", "No"]], [2.5*cm, 2.8*cm, 5.6*cm, 4.0*cm, 2.8*cm], fs=8), Spacer(1, 8),
   Table([[[Paragraph("<b>Step 1. Read the final confusion matrix (test images)</b>", AB),
            Paragraph(f"<b>Of every 100 images of known cows:</b> about {100*(fin['TP']-fin['wrong_id']):.0f} are accepted under the right name, about {100*fin['wrong_id']:.0f} is accepted under "
                      f"ANOTHER cow's name, and about {100*fin['FN']:.0f} go to a person.", AB), Spacer(1, 3),
            Paragraph(f"The green cell says {r1(fin['TP'])}% because it counts all accepted images: {r1(fin['TP']-fin['wrong_id'])}% right name + {r1(fin['wrong_id'])}% wrong name. "
                      f"Only the <b>{r1(fin['wrong_id'])}%</b> is a silent error.", AB), Spacer(1, 3),
            Paragraph(f"<b>Of every 100 images of strangers:</b> about {100*fin['TN']:.0f} go to a person and about {100*fin['FP']:.0f} are accepted. "
                      f"This is the red cell, <b>{r1(fin['FP'])}%</b>. All of it is silent error, because a stranger has no right name here.", AB)],
           img("eval_3_final_test.png", 8.0*cm)]], colWidths=[9.3*cm, 8.2*cm],
         style=[("VALIGN", (0,0), (-1,-1), "TOP"), ("LEFTPADDING", (0,0), (-1,-1), 0)]), Spacer(1, 3),
   Paragraph(f"<b>Step 2. Say how often each kind of cow walks in.</b> We assume that of 100 cows at the gate, {100*(1-sh):.0f} are known and {100*sh:.0f} are strangers. "
             "This is an assumption, not a measurement and not a number from the matrix: the data does not say how many strangers walk through a real gate.", AB), Spacer(1, 4),
   Paragraph("<b>Step 3. Put both together</b>", AB),
   Table([[Paragraph("Silent error = (share of known cows at the gate x share of known-cow images logged under a wrong name)<br/>"
                     "+ (share of strangers at the gate x share of stranger images accepted)<br/>"
                     f"= {1-sh:.2f} x {pct(bs['wrong_known'])} + {sh:.2f} x {pct(bs['false_accept'])} = <b>{pct(bs['silent'])}</b> (final result, test images)", AB)]], colWidths=[17.5*cm],
         style=[("BOX", (0,0), (-1,-1), .8, colors.HexColor("#8a8984")), ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#f0efec")), ("BOTTOMPADDING", (0,0), (-1,-1), 6), ("TOPPADDING", (0,0), (-1,-1), 5)]),
   Spacer(1, 4),
   Paragraph(f"<b>The same in cows:</b> of 10,000 passages, {10000*(1-sh):,.0f} are known cows and {10000*sh:,.0f} are strangers. "
             f"About {10000*(1-sh)*bs['wrong_known']['point']:.0f} known cows get a wrong name and about {10000*sh*bs['false_accept']['point']:.0f} strangers are accepted: "
             f"about {10000*bs['silent']['point']:.0f} wrong names, or {pct(bs['silent'])}.", AB), Spacer(1, 3),
   Paragraph(f"<b>Why A7 shows {pct(ex3['0.60'], 'silent')} at 0.60 and not {pct(bs['silent'])}.</b> A7 uses the images that CHOOSE the threshold (strangers accepted {r1(ex3['0.60']['row_rates']['FP'])}%). "
             f"This page uses the final test images (strangers accepted {r1(fin['FP'])}%). The final result is {pct(bs['silent'])}.", AB), Spacer(1, 3),
   Paragraph(f"<b>How it chooses the threshold.</b> In each split we calculate the silent error for 80 thresholds and take the smallest one with at most {100*p3['settings']['silent_target']:.0f}%. "
             f"The median of the 500 answers is {tau_f:.2f}. The confusion matrix and the ROC curve show what happens at each threshold; the silent error is the rule that picks one.", AB)]],
 [figure("A7. Four thresholds side by side", "eval_3a_four_thresholds.png", 14.5,
         f"the same confusion matrix at 0.28, 0.40, 0.60 and 0.70, on the images that choose the threshold (the final test is in A6b). The green cell is split into right name and wrong name. Wrong names without warning (silent error) go from {pct(ex3['0.28'], 'silent')} to {pct(ex3['0.40'], 'silent')}, "
         f"{pct(ex3['0.60'], 'silent')} and {pct(ex3['0.70'], 'silent')}; images sent to a person from {pct(ex3['0.28'], 'review')} to {pct(ex3['0.70'], 'review')}.",
         "0.28 and 0.40 are too loose. 0.70 is safe but sends about half of the passages to a person. 0.60 is close to our 1% target with far fewer checks."),
  [Paragraph("Final score of every confusion matrix", H2),
   tbl([["Confusion matrix", "Known, right name", "Stranger, rejected", "Final score", "Silent error"]] + score_rows, [6.5*cm, 3.0*cm, 3.0*cm, 2.5*cm, 2.5*cm], fs=7.6), Spacer(1, 3),
   Paragraph("<b>Final score (balanced accuracy)</b> = (known cows logged under the right name + strangers sent to a person) / 2. Stage 1 has no score because no stranger was tested. "
             "The score does not choose the threshold: it counts a wrong name and a check by a person as equally bad, and a wrong name is worse. We choose with the 1% limit on silent error.", AB),
   Paragraph(f"<b>Which one is best?</b> Of the four thresholds, 0.60 has the highest score ({r1(ex3['0.60']['accuracy']['balanced'])}%). Over all thresholds the highest is {bs4['threshold']:.2f} "
             f"({r1(bs4['balanced'])}%), only slightly higher, but its silent error is {pct(bs4, 'silent')}, above our 1% limit. So we keep 0.60.", AB)]],
 [figure("A7b. The same four thresholds on the ROC curve", "roc_four_thresholds.png", 16.0,
         "one curve, drawn four times. Up: known cows accepted. Right: strangers accepted. The best place is the top left corner. The orange point is the threshold of that panel.",
         f"raising the threshold moves the point down and to the left: fewer strangers pass, but more known cows go to a person. The area under the curve (AUC) is {roc['auc_choosing']:.3f} "
         f"on the images used to choose the threshold and {roc['auc_test']:.3f} on the test images; 1 is perfect and 0.5 is guessing. The curve shows the options, it does not choose. "
         f"We choose with the 1% limit on silent error. The vendor's way (the point where both errors are equal) would give {roc['eer']['threshold']:.2f} here, with a silent error of {pct(roc['eer'], 'silent')}.")],
 [figure("A8. The trade-off over all thresholds", "threshold_tradeoff.png", 15.5,
         "red: wrong names without warning. Blue: passages sent to a person. The dotted line is the 1% target. The shaded area shows how much the 500 splits differ.",
         "moving right lowers the red line and raises the blue one. We take the smallest threshold that brings red down to about 1%."),
  figure("A9. A bigger herd makes mistakes more likely", "herd_growth.png", 17.0,
         f"left: silent error at a fixed 0.60, measured with 4 to 28 cows (red) and estimated beyond that (grey). Right: the threshold needed to stay at 1%.",
         f"more registered cows means more chances to look like one of them. The error grows from {share(p4['measured']['4']['silent']['mean'])} with 4 cows to {share(p4['measured']['28']['silent']['mean'])} with 28. "
         "The grey points are an estimate, not a measurement.")],
 [figure("A10. A threshold that follows the herd size", "tau_rule.png", 17.0,
         "left: the threshold chosen for each herd size and the line fitted to it. Right: silent error with this rule (green) and with a fixed 0.60 (red).",
         "a small herd can use a lower threshold and needs fewer checks. The rule is tested for 4 to 20 cows only."),
  figure("A11. Some cows are harder, and dark images are harder", "per_cow_lighting.png", 17.0,
         f"left: how many cows reach each success rate. Right: success rate for dark, middle and bright images.",
         f"the average is {100*pcw['auto_ok_mean']:.0f}%, but the weakest cow reaches only {100*pcw['auto_ok_min']:.0f}%. Dark images do worse "
         f"({100*bb['low']['auto_ok']['point']:.0f}% against {100*bb['high']['auto_ok']['point']:.0f}%), but the ranges overlap, so this is a hint and not proof.")],
 [figure("A12. cow_083: two different cows under one id", "pair_cow_083_cow_083b.png", 17.0,
         "both rows had the label cow_083. The white patch is thin and branched in the top row, wide and solid in the bottom row. The dates overlap.",
         "these are almost certainly two cows, so this is a data error and not a model error. We gave the second cow the id cow_083b; the farm should confirm."),
  figure("A13. cow_081 and cow_136: one cow under two ids", "pair_cow_081_cow_136.png", 17.0,
         "the same coat pattern in both rows. cow_136 disappears just before cow_081 appears.",
         "the id was probably changed around 20 February 2020. We merge the two ids into cow_136, which gives this cow enough images to be tested. The farm should confirm.")],
 [figure("A14. cow_068 and cow_115: one cow under two ids", "pair_cow_068_cow_115.png", 17.0,
         "the same large white patch, the same small patch and the same dot in both rows. The two ids never share a day or a video.",
         "we merge cow_115 into cow_068. The model was trained on cow_068, so cow_115 is not new to it and we no longer test on it. The files cannot prove it, so the farm should confirm."),
  figure("A15. One image with a probably wrong label", "mislabel_img_01714.png", 14.0,
         "the suspect image next to other images of cow_095 (its label) and of cow_001.",
         "its embedding is close to cow_001 and far from cow_095. We moved it to cow_001. Both cows were in training, so our numbers do not change.")],
 [figure("A16. Several cows in one video", "video_vid_0926.png", 9.0,
         "images from one video, each with its own cow id. The coat patterns differ.",
         "the videos simply show several cows. We first took this for a label problem, checked it, and removed it from the list.")],
]
x10 = json.load(open(O / "step10_extra_cows.json"))
xm, x0, wn = x10["main"], x10["without_the_13"], x10["most_common_wrong_names"][0]
line = lambda name, d: [name, d["cows"], f"{d['herd']} / {d['cal_strangers']} / {d['test_strangers']}", f"{d['tau']['median']:.2f}", f"{pct(d['silent'])} ({ci(d['silent'])})", pct(d["review"]), pct(d["false_accept"])]
pages.append([
 figure("A17. The 13 cows with few images, and how we use them", "few_image_cows.png", 12.5,
        "how many images each of these cows has in each period. Red: fewer than needed. The numbers skip images taken in the 5-day gap.",
        "five of them have enough images to be registered and to choose the threshold, so they are used like any other cow. A cow with no test images still counts, because other cows can be confused with it. "
        "The other eight cannot be registered. They walk up as strangers in the test, because a stranger needs no registration."),
 [Paragraph("<b>What changed.</b> Our first version left these 13 cows out. We changed the rule after seeing its results, so we show both:", AB),
  tbl([["", "Cows used", "Registered / strangers to choose / to test", "Threshold", "Silent error (95% CI)", "To a person", "Stranger accepted"],
       line("First version, 13 cows left out", x0), line("Now, all cows used", xm)], [3.4*cm, 1.7*cm, 3.9*cm, 1.8*cm, 3.1*cm, 1.7*cm, 1.9*cm], fs=7.4),
  Spacer(1, 4),
  Paragraph("<b>What it means:</b> fewer strangers are accepted, but silent error is higher and passes our 1% target. The herd is bigger, and one new cow is easily confused with another (A18). "
            "The new numbers are less flattering and closer to a real farm, so they are the ones we report.", AB)]])
pages.append([
 figure("A18. Why cow_060 is logged as cow_009", "pair_cow_060_cow_009.png", 17.0,
        "both cows are black with two white patches, but the patches differ. In most images of cow_060 the left patch is far from the edge. On 2 March the image is cut and turned, so the patch touches the left edge, as it does on cow_009.",
        f"these are two different cows: both are present on 11 of the same days. {wn['logged_as']} accounts for {100*wn['share_of_wrong_names']:.0f}% of all wrong names in the test, always for {wn['cow']}. "
        "This is a model error caused by how the image is cut, not a label error. Several images per passage, or a check that the whole back is visible, should help.")])
own = O / "embedder" / "test.json"
if own.is_file():                                   # written by embedder/test_embedder.py, not by run_all.py
    own = json.load(open(own)); ov, oo = own["vendor"], own["ours"]
    oa = json.load(open(O / "embedder" / "validation.json"))["average"]; oe = json.load(open(O / "embedder" / "earlier_version.json"))
    ow = oo["most_common_wrong_names"][0]
    word = lambda k, up: "same" if r1(oo[k]["point"]) == r1(ov[k]["point"]) else "better" if (oo[k]["point"] > ov[k]["point"]) == up else "<b>worse</b>"
    pages.append([
     [Paragraph("A19. Our own embedder: how it was trained", H2),
      Paragraph("<b>What it is.</b> DINOv2 (a Vision Transformer trained by others on 142 million images without labels), fine-tuned by us on the cow images. The vendor's code is not used. "
                "An image goes in, 256 numbers come out. The loss (supervised contrastive) pulls images of the same cow together and pushes different cows apart.", AB), Spacer(1, 4),
      tbl([["Group", "Cows", "Images", "Used for"], ["Train", "94", "4,395", "learning"], ["Validation", "the same 94", "4,395", "checking the settings: 3 trainings, each learns from two thirds of the cows and is scored on the others"],
           ["Test", "50", "2,356", "the comparison with the vendor (A20), never for training"]], [3.0*cm, 2.0*cm, 2.4*cm, 10.1*cm], fs=8), Spacer(1, 5),
      Paragraph("<b>What is different from the vendor.</b> We split by cow and not by image. The image keeps its wide shape instead of being pressed into a square. "
                "A mirrored coat counts as a different cow, because it is a different pattern. The images of one cow in a batch come from different days.", AB), Spacer(1, 4),
      Paragraph("<b>Cows that look alike learn together.</b> After each epoch we list for every cow the 8 cows closest to it. Half of the batches are then filled with a few cows and their look-alikes, so the network has to find the small differences "
                f"(hard negative mining). This raised the validation score from {r1(oe['validation_average']['final_score'])}% to {r1(oa['final_score'])}%.", AB)],
     figure("Training", "embedder_training.png", 17.0,
            f"left: the loss of the final training on all 94 cows. Right: the final score on cows that were left out of the training, one bar per fold, and the average ({r1(oa['final_score'])}%).",
            "the loss cannot reach 0: every image has 3 partners of the same cow, so the lowest possible value is ln(3) = 1.10. The folds differ by several points, so the result depends on which cows are tested. The number of epochs is fixed at 12, because the final training leaves no cow out.")])
    pages.append([
     figure("A20. Our own embedder against the vendor's model", "embedder_vs_vendor.png", 16.0,
            "the same 50 cows, the same 500 splits and the same rule for choosing the threshold. Neither model was trained on these cows.",
            f"our threshold is {oo['threshold']['median']:.2f} and the vendor's {ov['threshold']['median']:.2f}. Each model has its own scale of similarity, so a higher threshold does not mean a better model."),
     [tbl([["Measure (95% CI)", "Vendor's model", "Our model", "Ours is"], ["Final score", f"{r1(ov['final_score'])}%", f"{r1(oo['final_score'])}%", "better" if oo["final_score"] > ov["final_score"] else "<b>worse</b>"]] +
          [[n, f"{pct(ov[k])} ({ci(ov[k])})", f"{pct(oo[k])} ({ci(oo[k])})", word(k, up)] for n, k, up in (("Sent to a person", "review", False), ("Logged correctly without help", "auto_correct", True),
           ("Stranger accepted", "false_accept", False), ("Known cow, wrong name", "wrong_known", False), ("Silent error", "silent", False))], [5.6*cm, 4.6*cm, 4.6*cm, 2.7*cm], fs=8), Spacer(1, 4),
      Paragraph(f"<b>Conclusion.</b> A trade-off. Our model sends far fewer passages to a person ({pct(oo['review'])} instead of {pct(ov['review'])}), but it accepts more strangers ({pct(oo['false_accept'])} instead of {pct(ov['false_accept'])}) "
                f"and its silent error is {pct(oo['silent'])}, above our 1% target and above the vendor's {pct(ov['silent'])}. With more strangers than the assumed 5% this gets worse. The intervals overlap and this is one training run, so we do not claim that it is better.", AB), Spacer(1, 4),
      Paragraph(f"<b>The test was used twice.</b> An earlier version (random batches, 74 training cows) was tested on the same 50 cows. The earlier version had a final score of {r1(oe['test']['final_score'])}%, a silent error of {pct(oe['test']['silent'])} "
                f"and accepted {pct(oe['test']['false_accept'])} of the strangers. The change was chosen on the validation folds, not on this test.", AB)],
     figure(f"Where the wrong names come from: {ow['cow']} and {ow['logged_as']}", "pair_cow_013_cow_076.png", 11.0,
            f"both cows are black with a white patch near the left end, but cow_013 has a large second patch at the other end and cow_076 only a small mark. {100*ow['share']:.0f}% of our wrong names are {ow['cow']} logged as {ow['logged_as']}.",
            "these are two different cows, present on 8 of the same days, so this is a model error. Next steps: several training runs, and several images per passage.")])
for k, figs in enumerate(pages):
    st.append(PageBreak())
    if k == 0:
        st.append(Paragraph("Appendix: the pipeline and the figures, step by step", T))
    for f in figs:
        st += f

doc = SimpleDocTemplate(str(R / "report" / "audit_report.pdf"), pagesize=A4, leftMargin=1.6*cm, rightMargin=1.6*cm,
                        topMargin=1.4*cm, bottomMargin=1.3*cm, title="Cattle re-ID audit")
doc.build(st)
print("ok")
