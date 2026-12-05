import math

import numpy as np
import pytest

from ambac_py import limits as L


def test_theta_m_and_omega_c_consistent():
    I, tau, s = 0.5, 250.0, math.radians(20)
    wc = L.omega_c(I, tau, s)
    # stopping from omega_c without delay uses exactly the margin s
    assert L.theta_m(wc, I, tau, 0.0) == pytest.approx(s, rel=1e-12)
    assert L.stop_reserve(wc, s, I, tau, 0.0) == pytest.approx(0.0, abs=1e-12)
    assert L.stop_reserve(wc, s, I, tau, 0.05) < 0          # any delay eats into the margin


@pytest.mark.parametrize("kind", ["lin", "quad", "fuse"])
def test_stopper_absorbs_design_energy(kind):
    """Integral of the stop torque over its stroke equals E = 3 tau s (the design energy)."""
    I, tau, s = 0.5, 250.0, math.radians(20)
    st = L.Stopper(kind, I, tau, s)
    q = np.linspace(0, s, 20001)
    tq = np.array([-st.torque(x, 1.0) for x in q])
    E = np.sum((tq[1:] + tq[:-1]) / 2 * np.diff(q))
    assert E == pytest.approx(3 * tau * s, rel=1e-4)   # the fuse jumps at q = 0
    assert st.torque(-0.01, 1.0) == 0.0                     # nothing before the stop


def test_stopper_rejects_unknown_kind():
    with pytest.raises(ValueError):
        L.Stopper("rubber", 1.0, 1.0, 0.1)


def _line_blocks(rng, a, b, n_blocks=4, n=40, sx=0.02, sy=0.02):
    blocks = []
    for _ in range(n_blocks):
        x = np.sort(rng.uniform(0, 1, n))
        y = a * x + b
        # x is measured with error (moved by the fit), y enters the constraint (like the gyro in stage 4)
        blocks.append(dict(meas=(x + rng.normal(0, sx, n))[:, None], y=y + rng.normal(0, sy, n)))
    return blocks


def _line_kw():
    sx, sy = 0.02, 0.02
    return dict(constraint=lambda Q, th, blk: (blk["y"] - th[0] * Q[:, 0] - th[1]) / sy,
                constraint_pattern=lambda n: [[i] for i in range(n)],
                sigma_meas=sx, bounds=([-10, -10], [10, 10]), x_scale=[1.0, 1.0])


def test_kinematic_fit_errors_in_variables():
    pytest.importorskip("scipy")
    from ambac_py.calib import kinematic_fit, sequential_fit
    rng = np.random.default_rng(11)
    a, b = 1.7, -0.3
    blocks = _line_blocks(rng, a, b)
    f = kinematic_fit(blocks, x0=[1.0, 0.0], **_line_kw())
    sd = np.sqrt(np.diag(f["cov"]))
    assert abs(f["x"][0] - a) < 4 * sd[0] and abs(f["x"][1] - b) < 4 * sd[1]
    assert 0.5 < f["chi2"] / f["ndf"] < 1.5
    seq = sequential_fit(blocks, x0=[1.0, 0.0], **_line_kw())
    # sequential update ends close to the batch fit (within a fraction of sigma)
    assert np.all(np.abs(seq[-1]["x"] - f["x"]) < 0.3 * sd)
    assert np.all(np.sqrt(np.diag(seq[-1]["cov"])) < np.sqrt(np.diag(seq[0]["cov"])))
