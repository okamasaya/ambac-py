import math

from ambac_py import units as u


def test_round_trip():
    assert 30 * u.cm / u.mm == 300.0
    assert math.isclose(180 * u.deg, math.pi)
    assert math.isclose(1 * u.kHz * u.ms, 1.0)
