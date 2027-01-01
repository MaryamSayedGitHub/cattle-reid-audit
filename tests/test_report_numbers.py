"""Every key number printed in the report must equal the value in outputs/*.json it claims to come from.
Each check finds a numeric phrase in the PDF text and compares it with a SPECIFIC JSON value (tolerance = rounding).
A stale or mistyped number in report/build_report.py makes the test fail."""
import json
import pathlib
import re

import pytest
from pypdf import PdfReader

ROOT = pathlib.Path(__file__).resolve().parents[1]
PDF = ROOT / "report" / "audit_report.pdf"


@pytest.fixture(scope="module")
def text():
    if not PDF.is_file():
        pytest.skip("report not built: run `uv run python run_all.py`")
    return re.sub(r"\s+", " ", " ".join(p.extract_text() for p in PdfReader(PDF).pages))


@pytest.fixture(scope="module")
def J(outputs):
    return outputs


def grab(pattern, text):
    m = re.search(pattern, text)
    assert m, f"phrase not found in the report: /{pattern}/"
    return [float(x) for x in m.groups()]


def close(found, expected, tol):
    assert len(found) == len(expected)
    for f, e in zip(found, expected):
        assert abs(f - e) <= tol, f"report says {f}, outputs say {e}"


def test_report_and_memo_fit_five_pages_and_the_appendix_follows():
    pages = [p.extract_text() for p in PdfReader(PDF).pages]
    assert "Memo for the farm manager" in pages[4].splitlines()[0]
    assert "Appendix" in pages[5].splitlines()[0]


def test_headline_silent_and_review(text, J):
    bs = J["step3_protocol"]["main"]["animal_bootstrap"]
    close(grab(r"wrong-cow rate falls to ([\d.]+)% of passages \(([\d.]+)-([\d.]+)%\)", text),
          [100 * bs["silent"][k] for k in ("point", "lo", "hi")], 0.051)
    close(grab(r"about ([\d.]+)% of passages sent to a person", text), [100 * bs["review"]["point"]], 0.051)


def test_vendor_threshold_numbers(text, J):
    vd = J["step3_protocol"]["main"]["vendor_threshold_0_28_on_test"]
    close(grab(r"silent error ([\d.]+)% of passages \(([\d.]+)-([\d.]+)%\), grows", text),
          [100 * vd["silent"][k] for k in ("median", "lo", "hi")], 0.051)
    close(grab(r"silent error ([\d.]+)% at 5% strangers", text), [100 * vd["silent"]["median"]], 0.051)
    close(grab(r"Strangers accepted ([\d.]+)% \(([\d.]+)-([\d.]+)%\)", text),
          [100 * vd["false_accept"][k] for k in ("median", "lo", "hi")], 0.51)


def test_silent_error_equation(text, J):
    p3 = J["step3_protocol"]
    b, s = p3["main"]["animal_bootstrap"], p3["settings"]["stranger_share"]
    known, wrong, strangers, accepted, silent = grab(r"= ([\d.]+) x ([\d.]+)% \+ ([\d.]+) x ([\d.]+)% = ([\d.]+)% \(final result", text)
    close([known, strangers], [1 - s, s], 1e-9)
    close([wrong, accepted, silent], [100 * b[k]["point"] for k in ("wrong_known", "false_accept", "silent")], 0.051)
    assert abs(known * wrong + strangers * accepted - silent) < 0.1        # the printed equation adds up
    m = J["evaluation_pipeline"]["stage3_fair_after_chosen"]["row_rates"]
    total, right, wrong_name = grab(r"green cell says ([\d.]+)% because it counts all accepted images: ([\d.]+)% right name \+ ([\d.]+)% wrong name", text)
    close([total, right, wrong_name], [100 * m["TP"], 100 * (m["TP"] - m["wrong_id"]), 100 * m["wrong_id"]], 0.051)
    assert abs(right + wrong_name - total) < 0.01 and wrong_name == wrong and round(100 * m["FP"], 1) == accepted  # matrix = equation


def test_pair_fpr_is_computed_not_typed(text, J):
    close(grab(r"Pair FPR at 0\.28 recomputed = ([\d.]+)%", text), [100 * J["step1_vendor_audit"]["reproduced"]["pair_fpr_at_0_28"]], 0.0006)


def test_enrolment_images_numbers(text, J):
    g = J["step3_protocol"]["enrolment_images_sweep"]
    close(grab(r"rank-1 among registered ([\d.]+)% \(([\d.]+)-([\d.]+)%\)", text),
          [100 * g["10"]["rank1_known"][k] for k in ("median", "lo", "hi")], 0.051)
    close(grab(r"([\d.]+)% with 1 enrolment image, ([\d.]+)% with 3, ([\d.]+)% with 5, ([\d.]+)% with 10", text),
          [100 * g[n]["rank1_known"]["median"] for n in ("1", "3", "5", "10")], 0.051)


def test_leakage_numbers(text, J):
    close(grab(r"([\d.]+)% same cow\+video in train", text), [100 * J["step1_vendor_audit"]["leakage"]["test_images_same_cow_same_video_in_train"]], 0.051)
    assert J["step1_vendor_audit"]["leakage"]["test_animals_also_in_train"] == "94/94" and "94/94" in text


def test_herd_growth_numbers(text, J):
    p4 = J["step4_herd_growth"]
    close(grab(r"Measured 4-28 cows: silent error ([\d.]+)% -> ([\d.]+)% at fixed ([\d.]+)\. Model-only extrapolation: ([\d.]+)% at 100, ([\d.]+)% at 500", text),
          [100 * p4["measured"]["4"]["silent"]["mean"], 100 * p4["measured"]["28"]["silent"]["mean"], p4["tau"],
           100 * p4["extrapolation_MODEL_ONLY"]["silent_at_fixed_tau"]["100"]["silent"],
           100 * p4["extrapolation_MODEL_ONLY"]["silent_at_fixed_tau"]["500"]["silent"]], 0.51)


def test_chosen_threshold_and_calibration_noise(text, J):
    p3 = J["step3_protocol"]
    close(grab(r"median of those thresholds is ([\d.]+) \(draw range ([\d.]+)-([\d.]+)\)", text),
          [p3["final_tau"]["median_of_draws"], p3["main"]["tau_per_draw"]["lo"], p3["main"]["tau_per_draw"]["hi"]], 0.0051)
    close(grab(r"tau ranged ([\d.]+)-([\d.]+) across draws", text), [p3["main"]["tau_per_draw"]["lo"], p3["main"]["tau_per_draw"]["hi"]], 0.0051)
    close(grab(r"A single fixed tau of ([\d.]+) applied to all splits gave ([\d.]+)% silent error, below per-draw calibration \(([\d.]+)%\)", text),
          [p3["final_tau"]["median_of_draws"], 100 * p3["fixed_tau_table_herd20_mean_over_draws"][str(p3["final_tau"]["median_of_draws"])]["silent"],
           100 * J["step6_robustness"]["main"]["silent"]["point"]], 0.051)


def test_threshold_table_rows(text, J):
    ft = J["step3_protocol"]["fixed_tau_table_herd20_mean_over_draws"]
    for t in ("0.55", "0.62", "0.7"):
        label = f"{float(t):.2f}"
        close(grab(rf"{re.escape(label)} ([\d.]+)% ([\d.]+)%", text), [100 * ft[t]["silent"], 100 * ft[t]["review"]], 0.051)
    chosen = str(J["step3_protocol"]["final_tau"]["median_of_draws"])
    close(grab(re.escape(f"{float(chosen):.2f}") + r" \(chosen\) ([\d.]+)% ([\d.]+)%", text), [100 * ft[chosen]["silent"], 100 * ft[chosen]["review"]], 0.051)


def test_rule_formula_in_report(text, J):
    r = J["step9_tau_rule"]["rule"]
    close(grab(r"Rule tau = ([\d.]+) \+ ([\d.]+)\*ln\(N\)", text), [r["a"], r["b"]], 0.0051)


def test_confusion_matrix_paragraph(text, J):
    ev = J["evaluation_pipeline"]
    before, after = ev["stage3_fair_before_0.28"], ev["stage3_fair_after_chosen"]
    close(grab(r"strangers accepted at 0\.28 is ([\d.]+)% here", text), [100 * before["row_rates"]["FP"]], 0.06)
    close(grab(r"favour the vendor threshold \(([\d.]+)% vs ([\d.]+)%\)", text),
          [100 * before["accuracy"]["farm_mix"], 100 * after["accuracy"]["farm_mix"]], 0.06)


def test_final_score_table(text, J):
    ev = J["evaluation_pipeline"]
    rows = [(r"never-seen cows added, 0\.28", ev["stage2_plus_51_unseen_0.28"]), (r"final test, before: 0\.28", ev["stage3_fair_before_0.28"]),
            (r"final test, after: ours \([\d.]+\)", ev["stage3_fair_after_chosen"])]
    rows += [(rf"choosing images, {re.escape(t)}", s) for t, s in ev["stage3a_calibration_examples"].items()]
    for label, s in rows:
        known, unknown, score, silent = grab(label + r" ([\d.]+)% ([\d.]+)% ([\d.]+)% ([\d.]+)%", text)
        close([known, unknown, score, silent], [100 * s["accuracy"][k] for k in ("known", "unknown", "balanced")] + [100 * s["silent"]], 0.051)
        assert abs((known + unknown) / 2 - score) < 0.11        # the printed score is the mean of the two printed numbers
    b = ev["best_final_score_on_calibration"]
    close(grab(r"Over all thresholds the highest is ([\d.]+) \(([\d.]+)%\), only slightly higher, but its silent error is ([\d.]+)%", text),
          [b["threshold"], 100 * b["balanced"], 100 * b["silent"]], 0.051)
    assert b["silent"] > J["step3_protocol"]["settings"]["silent_target"]


def test_own_embedder_table(text):
    file = ROOT / "outputs" / "embedder" / "test.json"
    if not file.is_file():
        pytest.skip("the embedder was not tested yet: run embedder/test_embedder.py")
    r = json.loads(file.read_text())
    close(grab(r"Final score ([\d.]+)% ([\d.]+)% (?:better|worse)", text), [100 * r[m]["final_score"] for m in ("vendor", "ours")], 0.051)
    close(grab(r"our threshold is ([\d.]+) and the vendor's (\d\.\d+)", text), [r[m]["threshold"]["median"] for m in ("ours", "vendor")], 1e-9)
    for label, key in (("Sent to a person", "review"), ("Stranger accepted", "false_accept"), ("Known cow, wrong name", "wrong_known"), ("Silent error", "silent")):
        n = grab(re.escape(label) + r" ([\d.]+)% \(([\d.]+)-([\d.]+)%\) ([\d.]+)% \(([\d.]+)-([\d.]+)%\) (?:better|worse|same)", text)
        close(n, [100 * r[m][key][k] for m in ("vendor", "ours") for k in ("point", "lo", "hi")], 0.051)
    # the vendor column must be the audit's own result, otherwise the comparison is not on the same test
    main = json.loads((ROOT / "outputs" / "step3_protocol.json").read_text())["main"]["animal_bootstrap"]
    assert r["vendor"]["silent"] == main["silent"] and r["vendor"]["review"] == main["review"]
    before = json.loads((ROOT / "outputs" / "embedder" / "earlier_version.json").read_text())
    valid = json.loads((ROOT / "outputs" / "embedder" / "validation.json").read_text())["average"]
    close(grab(r"raised the validation score from ([\d.]+)% to ([\d.]+)%", text), [100 * before["validation_average"]["final_score"], 100 * valid["final_score"]], 0.051)
    close(grab(r"earlier version had a final score of ([\d.]+)%, a silent error of ([\d.]+)% and accepted ([\d.]+)% of the strangers", text),
          [100 * before["test"]["final_score"], 100 * before["test"]["silent"]["point"], 100 * before["test"]["false_accept"]["point"]], 0.051)
