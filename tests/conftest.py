"""Shared fixtures. Tests that need the kit are SKIPPED (not failed) when KIT is not set; tests that read outputs/
are skipped until run_all.py has been run."""
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


@pytest.fixture(scope="session")
def kit_data():
    import load
    try:
        load.check_inputs()
    except SystemExit as e:
        pytest.skip(f"kit not available: {e}")
    return load.load()


@pytest.fixture(scope="session")
def outputs():
    if not (OUT / "step3_protocol.json").is_file():
        pytest.skip("outputs/ not generated yet: run `uv run python run_all.py` first")
    return {f.stem: json.loads(f.read_text()) for f in OUT.glob("*.json")}
