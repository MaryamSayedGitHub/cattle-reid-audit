"""One command reproduces every number, figure and the PDF report:   uv run python run_all.py
KIT must point to the folder that contains data/, embeddings/ and vendor/ (env var KIT, default ./kit)."""
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from load import check_inputs   # noqa: E402  (fails early with a clear message if KIT is wrong)

# (script, arguments). pair_grid makes the image evidence for the suspected duplicate ids.
STEPS = [("audit_vendor", []), ("open_set_preview", []), ("check_081_136", []),
         ("pair_grid", ["cow_068", "cow_115", "6"]), ("pair_grid", ["cow_081", "cow_136", "6"]), ("pair_grid", ["cow_068", "cow_017", "6"]),
         ("run_protocol", []), ("evaluation_pipeline", []), ("herd_growth", []), ("check_videos", []), ("robustness", []),
         ("check_mislabels", []), ("per_cow_lighting", []), ("tau_rule", [])]

check_inputs()
t0 = time.time()
for script, args in STEPS:
    print(f"[{time.time() - t0:5.0f}s] src/{script}.py {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, str(ROOT / "src" / f"{script}.py"), *args], cwd=ROOT / "src", check=True, stdout=subprocess.DEVNULL)
print(f"[{time.time() - t0:5.0f}s] report/build_report.py", flush=True)
subprocess.run([sys.executable, str(ROOT / "report" / "build_report.py")], cwd=ROOT / "report", check=True, stdout=subprocess.DEVNULL)
print("done: outputs/ (json, csv, figures) and report/audit_report.pdf")
