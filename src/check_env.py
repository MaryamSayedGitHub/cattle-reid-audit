"""Environment and input check. Run first:   uv run python src/check_env.py
Prints OK lines, or an actionable error. Nothing is written."""
import importlib
import sys

import numpy as np

import load

print(f"python {sys.version.split()[0]}", "OK" if sys.version_info >= (3, 12) else "-> this project needs Python 3.12 or newer")
bad = 0
for mod in ("numpy", "pandas", "sklearn", "matplotlib", "PIL", "reportlab"):
    try:
        print(f"{mod:11s} {getattr(importlib.import_module(mod), '__version__', 'ok')}")
    except ImportError:
        bad += 1; print(f"{mod:11s} MISSING  -> run: uv sync")
load.check_inputs()
meta, emb, splits, ta = load.load()
norms = np.linalg.norm(emb, axis=1)
print(f"KIT={load.KIT}")
print(f"images={len(meta)} animals={meta.animal_id.nunique()} embeddings={emb.shape} unit-norm={bool(np.allclose(norms, 1, atol=1e-3))}")
print(f"vendor split rows={len(splits)} (train/val/test={splits.split.value_counts().to_dict()}), train_animals.txt={len(ta)}")
print("IMAGES folder:", "present" if (load.KIT / "data" / "images").is_dir() else "MISSING (needed for brightness and figures)")
sys.exit(1 if bad else 0)
