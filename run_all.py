"""One command reproduces every number, figure and the PDF report:   uv run python run_all.py
KIT must point to the folder that contains data/, embeddings/ and vendor/ (env var KIT, default ./kit)."""
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
STEPS = ["audit_vendor", "open_set_preview", "check_081_136", "run_protocol", "herd_growth", "check_videos",
         "robustness", "check_mislabels", "per_cow_lighting", "tau_rule"]
t0 = time.time()
for s in STEPS:
    print(f"[{time.time() - t0:5.0f}s] src/{s}.py", flush=True)
    subprocess.run([sys.executable, str(ROOT / "src" / f"{s}.py")], cwd=ROOT / "src", check=True, stdout=subprocess.DEVNULL)
print(f"[{time.time() - t0:5.0f}s] report/build_report.py", flush=True)
subprocess.run([sys.executable, str(ROOT / "report" / "build_report.py")], cwd=ROOT / "report", check=True, stdout=subprocess.DEVNULL)
print("done: outputs/ (json, csv, figures) and report/audit_report.pdf")
