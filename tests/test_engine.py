import numpy as np
import pytest

import ambac_py as ambac
from ambac_py.engine import DummyEngine
from ambac_py.engine.contract import check_adapter, reference_arm


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_dummy_passes_contract(n):
    rep = check_adapter(lambda: DummyEngine(dt=1e-4), reference_arm(n))
    assert all(ok for _, ok, _ in rep)
    assert len(rep) >= 12


def test_dummy_independent_pendulums_contract():
    body = ambac.Body("two", [ambac.Joint("a", 0.2, 1.0), ambac.Joint("b", 0.5, 0.5)])
    check_adapter(lambda: DummyEngine(dt=1e-4), body)
    e = DummyEngine()
    e.load(body)
    e.reset({"a": (0.3, 0.0), "b": (-0.2, 0.0)})
    M = e.mass_matrix()
    assert M[0, 1] == 0.0 and M[0, 0] == pytest.approx(0.2)


def test_double_pendulum_mass_matrix_closed_form():
    m1, m2, l1, c1, c2 = 1.0, 0.7, 0.4, 0.2, 0.15
    body = ambac.Body("dp", [ambac.Joint("a", m1, c1, parent=None, link_length=l1),
                             ambac.Joint("b", m2, c2, parent="a", link_length=0.3)])
    e = DummyEngine()
    e.load(body)
    q2 = 0.7
    e.reset({"a": (0.2, 0.0), "b": (q2, 0.0)})
    M = e.mass_matrix()
    m11 = m1 * c1**2 + m2 * (l1**2 + c2**2 + 2 * l1 * c2 * np.cos(q2))
    m12 = m2 * (c2**2 + l1 * c2 * np.cos(q2))
    assert M[0, 0] == pytest.approx(m11) and M[0, 1] == pytest.approx(m12) and M[1, 1] == pytest.approx(m2 * c2**2)


def test_energy_conserved_without_torque():
    e = DummyEngine(dt=2e-4)
    e.load(reference_arm(3))
    e.reset({"shoulder": (1.0, 3.0), "elbow": (-0.5, -4.0), "wrist": (0.8, 6.0)})
    E0 = e.energy()
    e.step(5000)   # 1 s of a chaotic triple pendulum
    assert e.energy() == pytest.approx(E0, rel=1e-6)


def test_bad_tree_rejected():
    body = ambac.Body("bad", [ambac.Joint("a", 1, 0.1), ambac.Joint("b", 1, 0.1, parent="a")])
    with pytest.raises(ValueError):
        DummyEngine().load(body)


def test_contract_reports_failures():
    class Broken(DummyEngine):
        def step(self, n=1):
            return super().step(max(n - 1, 1))
    rep = check_adapter(lambda: Broken(dt=1e-4), reference_arm(2), strict=False)
    bad = [name for name, ok, _ in rep if not ok]
    assert "step(n) advances n dt" in bad
    with pytest.raises(AssertionError):
        check_adapter(lambda: Broken(dt=1e-4), reference_arm(2))
