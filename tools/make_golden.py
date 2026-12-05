"""Regenerate spec/golden/*.json from the Python reference (spec V3).

    python tools/make_golden.py

Only run this on purpose: a changed golden file is a behaviour change and needs a note in the PR.
"""
from pathlib import Path

from ambac_py import golden

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "spec" / "golden"
    for p in golden.write(out):
        print(p.relative_to(out.parents[1]), p.stat().st_size, "bytes")
