"""Narrow patch for Streamlit AppTest.

AppTest resolves `from_file("app.py")` relative to the calling test file, so
tests/test_app_smoke.py would look for tests/app.py. This conftest exposes
`app_path()` (the repo-root app.py) and turns it into an absolute path.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def app_path() -> str:
    return str(ROOT / "app.py")