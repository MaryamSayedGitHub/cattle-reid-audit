"""One command reproduces every number, figure and the PDF report:   uv run python run_all.py
KIT must point to the folder that contains data/, embeddings/ and vendor/ (env var KIT, default ./kit)."""
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from load import check_inputs   # noqa: E402  (fails early with a clear message if KIT is wrong)

# The whole project in order: (script, arguments, what it does).
# load.py is used by every step: it reads the kit, checks it and corrects the wrong ids (cow_083, cow_081, cow_115, img_01714).
STEPS = [
    ("audit_vendor", [], "vendor: reproduce 99.7%, measure leakage (ids as delivered)"),
    ("open_set_preview", [], "vendor: first look at cows the model never saw"),
    ("check_videos", [], "data: videos with several cows, same cow and video in train and test"),
    ("check_mislabels", [], "data: images that fit another cow better than their own label"),
    ("check_081_136", [], "data: one cow under two ids?"),
    ("pair_grid", ["cow_081", "cow_136", "6"], "data: images of cow_081 and cow_136"),
    ("pair_grid", ["cow_068", "cow_115", "6"], "data: images of cow_068 and cow_115"),
    ("pair_grid", ["cow_068", "cow_017", "6"], "data: images of cow_068 and cow_017"),
    ("pair_grid", ["cow_083", "cow_083b", "6"], "data: the two cows that were stored as cow_083"),
    ("pair_grid", ["cow_060", "cow_009", "6"], "data: two cows the model confuses"),
    ("run_protocol", [], "protocol: 500 random splits, choose the threshold, score it"),
    ("evaluation_pipeline", [], "protocol: confusion matrices, vendor test -> unseen cows -> ours"),
    ("roc_curve", [], "protocol: ROC curve with four example thresholds"),
    ("robustness", [], "checks: other time windows"),
    ("extra_cows", [], "checks: the 13 cows with few images, and the result without them"),
    ("herd_growth", [], "checks: bigger herds"),
    ("per_cow_lighting", [], "checks: weak cows and dark images"),
    ("tau_rule", [], "checks: threshold rule by herd size"),
]

check_inputs()
t0 = time.time()
for n, (script, args, what) in enumerate(STEPS, 1):
    print(f"[{time.time() - t0:5.0f}s] {n:2d}/{len(STEPS) + 1} {what}  (src/{script}.py)", flush=True)
    subprocess.run([sys.executable, str(ROOT / "src" / f"{script}.py"), *args], cwd=ROOT / "src", check=True, stdout=subprocess.DEVNULL)
print(f"[{time.time() - t0:5.0f}s] {len(STEPS) + 1}/{len(STEPS) + 1} report: PDF from outputs/  (report/build_report.py)", flush=True)
subprocess.run([sys.executable, str(ROOT / "report" / "build_report.py")], cwd=ROOT / "report", check=True, stdout=subprocess.DEVNULL)
print("done: outputs/ (json, csv, figures) and report/audit_report.pdf")
