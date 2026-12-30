"""Builds report/audit_report.pdf (4 pages report + 1 page memo) from outputs/*.json and figures."""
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
bs = p3["main"]["animal_bootstrap"]; vd = p3["main"]["vendor_threshold_0_28_on_test"]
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
       Paragraph("Auditor report (pages 1-4) and memo for the farm manager (page 5). Every number comes from "
                 "<font name='DVB'>python run_all.py</font> (see README); seeds are fixed.", S),
       Paragraph("1. Verdict in one paragraph", H1),
       Paragraph(
        "The vendor's 99.7% is arithmetically correct but does not describe farm use. Their test set holds the same 94 cows as "
        "training (94/94), 61.6% of test images show the same cow in the same video as a training image, and the 0.28 threshold "
        "was picked on the test set. No unregistered animal is ever tested. Measured the way a farm would use it (cows the model "
        f"never trained on, enrolled 5+ days earlier, strangers present), the vendor's 0.28 threshold logs a stranger as a "
        f"registered cow <b>{100*vd['false_accept']['median']:.0f}%</b> of the time. The model itself is reasonable: "
        f"with a threshold of 0.58 the silent wrong-cow rate falls to <b>{pct(bs['silent'])}</b> of passages ({ci(bs['silent'])}), "
        f"at the price of about <b>{pct(bs['review'])}</b> of passages sent to a person. <b>Recommendation: conditional go</b> "
        "as a decision-support tool with human review, not as an unattended system.", B),
       Paragraph("2. Claim audit (13 claims, full evidence in claims.csv)", H1)]
rows = [["#", "Vendor claim", "Verdict", "Key evidence"]]
cl = list(csv.DictReader(open(O / "claims.csv", encoding="utf-8")))
short = {
 0: ("Supported (capability); breed not checkable", "embed.py: one image -> one 256-d embedding, no tag input. Breed absent from metadata."),
 1: ("Number supported / contradicted as evidence for new cows", "Re-run rank-1 = 0.997, but gallery = train images of the same 94 cows. Fair protocol: rank-1 among registered 97.9% (93.8-100%), median best-match similarity ~0.70 vs 0.94."),
 2: ("Number supported / misleading", "EER 0.0017 reproduced (2,533 genuine / 212,963 impostor pairs), but test-vs-test of seen animals, no strangers, threshold set on test."),
 3: ("Contradicted", "prepare_data.py line 27 splits images, docstring says animals. 94/94 test cows in train; 27/27 dates shared; 61.6% same cow+video in train."),
 4: ("Supported", "splits.csv: 3,061 train images, 94 animals."),
 5: ("Supported (counts)", "657 test images / 94 animals, but the same 94 as training."),
 6: ("Supported", "model.py, config.yaml: ResNet-50, ArcFace, 256-d, L2-norm, cosine."),
 7: ("Arithmetic supported / contradicted as operating point", f"0.28 = rounded test-set EER point. Strangers accepted {100*vd['false_accept']['median']:.0f}% ({ci({'lo':vd['false_accept']['lo'],'hi':vd['false_accept']['hi']})}); silent error {r1(vd['silent']['median'])}% at 5% strangers."),
 8: ("True for seen-cow pairs; contradicted for the gate system", f"Pair FPR at 0.28 recomputed = {100*p1['reproduced']['pair_fpr_at_0_28']:.3f}%, so <2% holds for pairs of seen cows. With strangers: silent error {pct(vd['silent'], 'median')} of passages ({ci(vd['silent'])}), grows with herd size."),
 9: ("Supported (partly)", "Rank-1 among registered: 86.9% with 1 enrolment image, 95.6% with 3, 96.4% with 5, 97.9% with 10. Identification is easy, rejecting strangers is hard."),
 10: ("Cannot be checked (outdoor); weak hint dim images do worse", "All images indoor, 12:00-15:xx, no metadata. Brightness proxy: correct auto-log 78% (70-86) darkest third vs 92% (84-98) brightest; overlapping CIs."),
 11: ("Cannot be checked (evidence against)", "Only 145 animals, 36 usable. Measured 4-28 cows: silent error 0.2% -> 1.4% at fixed 0.58. Model-only extrapolation: 4.9% at 100, 21% at 500."),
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
       Table([[img("eval_1_vendor_test.png", 7.1*cm), img("eval_2_unseen_cows.png", 7.1*cm)]]),
       Paragraph("Left: the vendor's own test has no unknown cow, so rejection was never measured. Right: the same gallery and threshold with the "
                 "51 never-trained cows added. Every one of their images is accepted as a registered cow.", S)]
st.append(PageBreak())

# ---------------- PAGE 2 ----------------
st += [Paragraph("3. Evaluation design and why", H1)]
rows = [["Design choice", "Why (what it prevents)"],
 ["Only never-trained animals (51 -> 36 after time filters)", "The model cannot have memorised them. Vendor's test used 94/94 trained cows."],
 ["Split by cow, not by image, into registered herd (20) / calibration strangers (8) / test strangers (8)", "Threshold is chosen on one set of cows and judged on different cows, so it is not tuned on what it is scored on. Images of one cow are not independent."],
 ["Enrol with images up to 2020-02-16, test from 2020-02-21 (>= 5 days gap), 10 enrolment images", "A farm registers once and tests days later. A video never spans two days (checked: 0 videos), so there is no shared video between gallery and probe."],
 ["Open-set scoring: best match among the herd; accept if similarity >= tau", "Reports the three outcomes a farm cares about: correct auto-log, sent to a person, silent wrong-cow log."],
 ["Silent error = wrong registered cow + stranger accepted, assuming 5% of passages are strangers", "One headline harm number. The 5% share is an assumption, not from data (sensitivity: 1% strangers gives tau 0.54)."],
 ["500 random animal-level splits, seed fixed; 95% band across splits", "Removes dependence on one lucky split."],
 ["Cow-level bootstrap for confidence intervals", "Resampling images would give falsely narrow intervals, because images of one cow are correlated."],
 ["cow_081 / cow_136 excluded, then merged as a sensitivity run", "Probable single cow with two ids. Merged results are the same (silent 0.86% vs 0.75% median, same tau)."]]
st.append(tbl(rows, [6.4*cm, 11.1*cm], fs=7))
st += [Paragraph("Results at the chosen threshold (36 never-trained cows, herd of 20, cow-level bootstrap, 95% CI)", H2)]
rows = [["Measure", "Vendor tau 0.28", "Our tau 0.58"],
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
st.append(Paragraph("Silent error stays at 1.2-1.5% in every setting, so the result is not fragile to the window. It is slightly above the 1% target in all of them: "
                    "the target is approximately met, not exactly. The tau median moves 0.49-0.59 with herd size and window.", S))
acc = lambda k, m: "not tested" if ev[k]["accuracy"][m] is None else f"{r1(ev[k]['accuracy'][m])}%"
st += [Paragraph("Confusion matrix of the known / unknown decision, stage by stage (evaluation_pipeline.py)", H2)]
rows = [["Stage", "Threshold", "Known accuracy", "Unknown accuracy", "Balanced"]]
for k, name, tau in (("stage1_vendor_test_0.28", "1. Vendor test: the 94 trained cows, new images", "0.28"),
                     ("stage2_plus_51_unseen_0.28", "2. Same gallery, 51 never-trained cows added as unknown", "0.28"),
                     ("stage3_fair_before_0.28", "3. Fair protocol, before", "0.28"),
                     ("stage3_fair_after_chosen", "3. Fair protocol, after", "chosen per draw (median 0.58)")):
    rows.append([name, tau, acc(k, "known"), acc(k, "unknown"), acc(k, "balanced")])
st.append(tbl(rows, [7.0*cm, 3.7*cm, 2.3*cm, 2.5*cm, 2.0*cm], fs=7))
note = Paragraph("Known accuracy = registered cow logged under its own id; unknown accuracy = stranger called unknown; balanced = their mean. "
                    "Cells pool all images of the 500 draws, so strangers accepted at 0.28 is "
                    f"{r1(ev['stage3_fair_before_0.28']['row_rates']['FP'])}% here and {r1(vd['false_accept']['median'])}% as the median draw above. "
                    f"Plain accuracy at 5% strangers would favour the vendor threshold ({acc('stage3_fair_before_0.28', 'farm_mix')} vs {acc('stage3_fair_after_chosen', 'farm_mix')}): "
                    "strangers are rare and a check by a person counts the same as a wrong name. That is why we choose on silent error, not accuracy. "
                    "Right: four example thresholds on the calibration part (the protocol tries 80).", S)
two = Table([[[img("eval_3_before_after.png", 8.9*cm), Spacer(1, 4), note], img("eval_3a_four_thresholds.png", 8.0*cm)]], colWidths=[9.2*cm, 8.3*cm])
two.setStyle(TableStyle([("VALIGN", (0,0), (-1,-1), "TOP"), ("LEFTPADDING", (0,0), (-1,-1), 1), ("RIGHTPADDING", (0,0), (-1,-1), 3)]))
st.append(two)
st.append(PageBreak())

# ---------------- PAGE 3 ----------------
st += [Paragraph("4. Data inspection (full list in data_issues.csv)", H1)]
rows = [["Affected ids", "Issue", "Evidence", "Data or model?"],
 ["cow_081, cow_136", "Probable id switch on 2020-02-20", "136 seen only 02-10..02-19, 081 only 02-21..03-06, never the same day. 14 of 17 probes of 081 have 136 as best match (mean sim 0.437 vs 0.019 for others).", "Data (needs farm confirmation)"],
 ["cow_068, cow_115", "Probable duplicate identity or look-alikes", "Same white-patch pattern in sampled frames. Cross sim 0.773 vs within 0.809 / 0.741. 14 probes of cow_115 match cow_068 above 0.85. No shared day or video.", "Data (cannot be proven from files)"],
 ["img_01714 (label cow_095)", "Probably mislabelled image", "Similarity to its 70 sibling images median 0.006; to cow_001 images median 0.920. 1 of 6,750 images passes the strong test. No effect on our numbers.", "Data"],
 ["13 animals: cow_006, 037, 056, 066, 117, 119, 133 (7 dropped by vendor, min_images=10) and 009, 047, 050, 051, 088, 108", "Too few images or too short a date window for a time split", "15 of 51 never-trained animals lack gallery or probe images under our split, leaving 36.", "Data coverage"],
 ["cow_076, 083, 055, 013 (+ pairs 076/017, 055/140, 013/140)", "Unstable appearance, not a label error", "72 images fit another cow better than their own label; 27 sit in the two duplicate pairs above. The other 45 come from cows with low within-cow similarity (cow_076 0.38, cow_083 0.34).", "Model failure"],
 ["839 of 2,492 videos with 2+ animals", "Checked and found sound", "See 'What did not work' (a) below.", "No issue"],
 ["Exact duplicate files", "None", "0 duplicate image files.", "No issue"]]
st.append(tbl(rows, [3.7*cm, 3.3*cm, 7.5*cm, 3.0*cm], fs=6.8))
st.append(Spacer(1, 3))
im = Table([[img("pair_cow_081_cow_136.png", 8.6*cm), img("mislabel_img_01714.png", 8.6*cm)]])
st.append(im)
st.append(Paragraph("Left: cow_081 vs cow_136 (same body pattern, consecutive date ranges). Right: img_01714 labelled cow_095. "
                    "Other figures: pair_cow_068_cow_115.png, pair_cow_068_cow_017.png, video_vid_0926.png.", S))
st += [Paragraph("Leakage in the vendor split (measured)", H2),
       Paragraph("94/94 test animals appear in train; 27/27 test dates appear in train; 385 of 544 test videos also appear in train; "
                 "61.6% of test images have the same cow in the same video in train; and 2.7% of genuine verification pairs come from the same video. "
                 "Of 145 animals, 51 were never in training. With the vendor's own 0.28 threshold, all 2,376 probes of those 51 animals were accepted as some registered cow "
                 "(rate 1.0 in the closed first look), which is why the vendor threshold is not usable.", B)]
pcl = json.load(open(O / "step8_per_cow_lighting.json"))
bb = pcl["by_brightness"]; pcw = pcl["per_cow"]
st += [Paragraph("Averages hide weak cows, and dim images are harder", H2),
       Paragraph(f"At tau 0.58 (herd 20, 200 draws, 36 cows) a registered cow is logged correctly without help {100*pcw['auto_ok_mean']:.0f}% of the time on average, "
                 f"but the worst cow only {100*pcw['auto_ok_min']:.0f}% and {100*pcw['share_below_70pct']:.0f}% of cows are below 70% (per_cow.csv). "
                 "Strangers are accepted unevenly: cow_060 42% and cow_090 24% of the time, because they are look-alikes of each other (cross-similarity 0.52 vs 0.76 within; not a duplicate id), against about 8% overall. "
                 "Lighting: all images are indoor and taken 12:00-15:xx, so the vendor's pasture claim cannot be tested. By brightness third, correct auto-log is "
                 f"{100*bb['low']['auto_ok']['point']:.0f}% ({100*bb['low']['auto_ok']['lo']:.0f}-{100*bb['low']['auto_ok']['hi']:.0f}) dark, {100*bb['mid']['auto_ok']['point']:.0f}% mid, "
                 f"{100*bb['high']['auto_ok']['point']:.0f}% ({100*bb['high']['auto_ok']['lo']:.0f}-{100*bb['high']['auto_ok']['hi']:.0f}) bright. "
                 "The intervals overlap and brightness is mixed up with which cow and day, so this is a hint to check on the farm, not a finding.", B)]
st += [Paragraph("What did not work / what we got wrong", H2),
       Paragraph("(a) We first flagged 839 multi-animal videos as a label problem. Different cows in one video have median similarity 0.002 (random pairs -0.009, none above 0.8) and the same cow 0.897: they are multi-cow clips, so we removed the issue (figures/video_vid_0926.png shows 6 distinct cows). "
                 "(b) Our first 'drop the suspected cows' check gave an empty set and the same number; it did not test anything, so we replaced it with the real merge test. "
                 "(c) The vendor-style 73.8% 'test images with a video in train' is misleading because a video can hold several cows; the identity-level figure is 61.6%. "
                 "(d) Calibrating on only 8 strangers is noisy: tau ranged 0.46-0.64 across draws. A single fixed tau of 0.58 applied to all splits gave 0.84% silent error, better than per-draw calibration (1.07%).", B)]
st.append(PageBreak())

# ---------------- PAGE 4 ----------------
st += [Paragraph("5. Threshold choice and what to expect", H1),
       Paragraph("<b>How tau = 0.58 was chosen.</b> For each of 500 random animal-level splits we picked the smallest threshold whose silent-error rate on 8 "
                 "calibration strangers plus the registered herd is at most 1% (assuming 5% strangers). The median of those thresholds is 0.58 (draw range 0.46-0.64). "
                 "It was then scored on a different set of 8 test strangers and on later-date images of the registered cows, so the number is not tuned on what it is scored on. "
                 "The 1% target is our assumption and must be agreed with the farm.", B),
       img("threshold_tradeoff.png", 7.6*cm)]
ft = p3["fixed_tau_table_herd20_mean_over_draws"]      # computed by run_protocol.py (mean test curves over 500 draws)
rows = [["Threshold (herd about 20)", "Silent error", "Sent to a person"]] + \
       [[f"{float(t):.2f}" + (" (chosen)" if abs(float(t) - p3["final_tau"]["median_of_draws"]) < 1e-9 else ""),
         f"{100*ft[t]['silent']:.2f}%", f"{r1(ft[t]['review'])}%"] for t in ("0.55", "0.58", "0.62", "0.7")]
st.append(tbl(rows, [5*cm, 3.5*cm, 3.5*cm], fs=7.2))
st.append(Paragraph("Fixed-tau runs over all splits; the 1.07% in section 3 is per-draw calibration, which is noisier. "
                    "The silent error at fixed 0.58 for a herd of 20 appears as 1.0% (herd-growth table), 0.9% (rule table) and 0.84% (this table): "
                    "three Monte-Carlo designs with different seeds, strangers and herd draws, so differences of up to 0.2 points are sampling noise.", S))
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
        ["Silent error, fixed 0.58"] + [f"{r1(v1[str(n)]['fixed_058']['silent']['mean'])}%" for n in (4, 8, 12, 16, 20)],
        ["Sent to a person, fixed 0.58"] + [f"{100*v1[str(n)]['fixed_058']['review']['mean']:.0f}%" for n in (4, 8, 12, 16, 20)]]
st.append(tbl(rows, [5.4*cm]+[2.4*cm]*5, fs=7))
st.append(Paragraph(
    "Fitted on the calibration window only (early probes + 8 calibration strangers), scored on the later window with 8 different strangers (300 draws; ranges in step9_tau_rule.json). "
    f"Cow-disjoint cross-check (fit on 18 cows, score on the other 18; 20 splits; herds 4-10): silent error {r1(cc1['4']['rule']['mean'])}-{r1(cc1['10']['rule']['mean'])}%, so the rule is optimistic on unseen cows. "
    f"A 0.5%-target variant (tau = {mv['a']:.2f} + {mv['b']:.3f}*ln(N), added after seeing the cross-check, so a choice and not a blind test) gives "
    f"{r1(cc5['4']['rule']['mean'])}-{r1(cc5['10']['rule']['mean'])}% there, with {100*cc5['4']['review']['mean']:.0f}-{100*cc5['10']['review']['mean']:.0f}% of passages sent to a person. "
    f"Above 20 cows the rule is NOT validated (it would ask for {rl['extrapolated_NOT_VALIDATED']['28']:.2f} at 28, {rl['extrapolated_NOT_VALIDATED']['100']:.2f} at 100 cows, which would send most passages to a person).", S))
st += [Paragraph("Expectations and limits", H2),
       Paragraph("For a herd near 20: about 8 in 10 passages logged correctly without help, about 2 in 10 sent to a person, about 1 in 100 logged as the wrong cow (cow-level 95% CI 0.5-1.8%; a single herd can range 0-3.9%). "
                 "Limits: 36 cows only, one farm, two months, the 5% stranger share and 1% target are assumptions, tau from 8 calibration cows is noisy, and a few cows are much worse than the average. "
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
       Paragraph("Out of every 100 cows through the gate: about 80 are recognised correctly by themselves, about 18 are sent to a person to check, "
                 "and about 1 is wrongly named as another cow without anyone noticing. Those are our best estimates for a herd of about 20 cows; "
                 "with only 36 cows tested, the 'wrong cow' figure could honestly be anywhere from about half a cow to nearly 2 in 100.", MB),
       Paragraph("Conditions for going ahead", MH),
       Paragraph("1. Do not use the vendor's settings. Use our stricter setting and have staff check every 'unknown' flag. Plan for about 1 in 5 passages needing a person.<br/>"
                 "2. Re-check the settings whenever the herd grows by about a quarter, or when you buy or sell animals. We provide a simple table of settings by herd size, tested up to 20 cows only. More cows means more chances of a look-alike: "
                 "at 100 cows our rough estimate is about 5 wrong names per 100 unless the settings are tightened further.<br/>"
                 "3. Do not buy on the vendor's '500 cows' claim. We tested up to 28 cows and the trend goes the wrong way. Ask the vendor to prove it on your herd.<br/>"
                 "4. Do not use it for anything where one wrong name is costly (medication, culling, milk withdrawal) without a second check.<br/>"
                 "5. Pay in stages: a trial period first, final payment after the trial numbers match what we describe here.", MB),
       Paragraph("Questions only you can answer", MH),
       Paragraph("Is one wrong name per 100 passages acceptable, or do you want fewer? (We assumed 1 in 100.) "
                 "Roughly what share of passages are strangers? (We assumed 5 in 100.) "
                 "Are cows 081 and 136, and cows 068 and 115, really the same animals under two ID numbers? Please check your records.", MB),
       Paragraph("What to collect next", MH),
       Paragraph("1. A few weeks of passages from your own herd with a person confirming each cow, so we can test on your real animals and lighting.<br/>"
                 "2. Photos taken early morning, evening, wet and dirty conditions, and with two cows close together.<br/>"
                 "3. Records of every cow added, sold, or renumbered, with dates.<br/>"
                 "4. A note on when ID numbers were changed, so mix-ups can be separated from system errors.<br/>"
                 "5. At least 10 photos per new cow at registration, taken on different days.", MB)]

doc = SimpleDocTemplate(str(R / "report" / "audit_report.pdf"), pagesize=A4, leftMargin=1.6*cm, rightMargin=1.6*cm,
                        topMargin=1.4*cm, bottomMargin=1.3*cm, title="Cattle re-ID audit")
doc.build(st)
print("ok")
