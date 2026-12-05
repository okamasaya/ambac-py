import math

import numpy as np
import pytest

from ambac_py.models import lipm, pendulum


def test_rk4_small_angle_matches_analytic():
    w0, dt = 2 * math.pi / 1.7, 0.01
    x = [0.01, 0.0, w0, 0.0, 0.0]
    t = 0.0
    for _ in range(170):
        th, om = pendulum.rk4(x, dt)
        x = [th, om, *x[2:]]
        t += dt
    assert x[0] == pytest.approx(0.01 * math.cos(w0 * t), abs=2e-7)


_OM_LIPM = math.sqrt(9.81 / 0.8)


def _lipm_data(n=3000, dt=1e-3, om=_OM_LIPM, seed=3):
    rng = np.random.default_rng(seed)
    c = np.zeros((n, 2)); v = np.zeros((n, 2)); p = np.zeros((n, 2))
    c[0] = [0.01, -0.02]
    for k in range(1, n):
        p[k - 1] = c[k - 1] + 0.3 * v[k - 1] / om        # capture-point-like feedback keeps it bounded
        a = om ** 2 * (c[k - 1] - p[k - 1])
        v[k] = v[k - 1] + dt * a
        c[k] = c[k - 1] + dt * v[k - 1]
    p[-1] = p[-2]
    zk = c + rng.normal(0, 0.005, c.shape)
    pm = p + rng.normal(0, 0.002, p.shape)
    return dict(c=c, v=v, z=zk, p=pm, dt=dt, om=om)


def test_lipm_kf_tracks_state():
    d = _lipm_data()
    kf = lipm.LipmKF(d["om"], sw=1.0, sr=0.005)
    est = np.array([np.r_[kf.step(d["z"][k], d["p"][k], d["dt"])] for k in range(len(d["z"]))])
    err_c = np.sqrt(np.mean((est[1000:, :2] - d["c"][1000:]) ** 2))
    assert err_c < 0.005  # better than the raw 5 mm measurement


def test_lipm_uc_linear_matches_handwritten():
    pytest.importorskip("uc_automail")
    d = _lipm_data(n=500)
    kf = lipm.LipmKF(d["om"]); uc = lipm.LipmUC(d["om"], method="ekf")
    for k in range(len(d["z"])):
        c1, v1 = kf.step(d["z"][k], d["p"][k], d["dt"])
        c2, v2 = uc.step(d["z"][k], d["p"][k], d["dt"])
    np.testing.assert_allclose(np.r_[c1, v1], np.r_[c2, v2], rtol=0, atol=1e-9)


def test_period_filter_recovers_w0():
    pytest.importorskip("uc_automail")
    rng = np.random.default_rng(5)
    w0, gam, b1, sig, dt = 2 * math.pi / 1.6, 0.003, 0.004, 0.003, 0.01
    t = np.arange(0, 30, dt)
    x = [0.15, 0.0, w0, gam, 0.0]
    om = np.empty(len(t))
    for k in range(len(t)):
        om[k] = x[1]
        th, o = pendulum.rk4(x, dt)
        x = [th, o, *x[2:]]
    y = om + b1 + rng.normal(0, sig, len(t))
    for method in ("ukf", "ekf"):
        r = pendulum.period_filter(t, y, x0=dict(th_a=0.15, om_a=0.0, w0=w0 * 1.01, gam=gam), static=dict(rho1=0.0, sig1=sig, b1=b1),
                                   method=method, noise="white")
        assert abs(r["w0"] - w0) < 4 * r["sd_w0"], (method, r)
        assert 0.7 < r["nis"] < 1.3
