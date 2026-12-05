"""V3: the package reproduces the stored golden vectors (spec/golden/*.json)."""
from pathlib import Path

import pytest

from ambac_py import golden

GOLDEN = Path(__file__).resolve().parents[1] / "spec" / "golden"


@pytest.mark.parametrize("group", sorted(golden.GROUPS))
def test_golden(group):
    bad = golden.compare(GOLDEN / f"{group}.json")
    assert not bad, "\n".join(bad[:20])


def test_golden_roundtrip_exact(tmp_path):
    """Writing and reading back keeps every float bit for bit (repr round-trip, inf as strings)."""
    golden.write(tmp_path)
    for g in golden.GROUPS:
        assert golden.compare(tmp_path / f"{g}.json") == []
