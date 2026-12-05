"""Damped pendulum observed by a gyro: sequential period estimation.

Extracted from sims/bangai02_uc_ukf.py (simulation_AMBAC, side story 02).
The arithmetic is kept identical so that results reproduce bit for bit.

State: [theta, omega, w0, gamma, beta, b1] (+ n for AR(1) gyro noise)
  theta'' = -w0^2 sin(theta) - 2 gamma theta' - beta theta' |theta'|
  observation = theta' + b1 (+ n)
"""
from __future__ import annotations

import math
import time

import numpy as np

from ..calib.diagnostics import innovation_stats
from ..calib.filters import num_jac, require_uc

STATE_NAMES = ["th", "om", "w0", "gam", "beta", "b1"]


def rk4(x, dt, nsub=2):
    """Advance (theta, omega) by dt with nsub RK4 sub-steps; parameters taken from x[2:5]."""
    th, om, w0, gam, beta = x[:5]
    h = dt / nsub
    f = lambda a, b: (b, -w0 ** 2 * math.sin(a) - 2 * gam * b - beta * b * abs(b))  # noqa: E731
    for _ in range(nsub):
        k1 = f(th, om); k2 = f(th + h / 2 * k1[0], om + h / 2 * k1[1])
        k3 = f(th + h / 2 * k2[0], om + h / 2 * k2[1]); k4 = f(th + h * k3[0], om + h * k3[1])
        th += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); om += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return th, om


def period_filter(t, y, *, x0, static, method="ukf", noise="white", diagnostics=True):
    """Estimate the pendulum's w0 from one gyro with UC-AutoMaiL's UKF or EKF.

    t, y   : sample times [s] and gyro readings [rad/s]
    x0     : initial guess {"th_a", "om_a", "w0", "gam"}
    static : gyro noise from a still interval {"rho1" (lag-1 correlation per 10 ms), "sig1", "b1"}
    method : "ukf" or "ekf"
    noise  : "white" (R = sig1^2) or "ar1" (AR(1) noise n added to the state)
    Returns w0, its sigma, run time, NIS and lag-1 autocorrelation (by hand and,
    if available, from uc_automail.filter_diagnostics with the Ljung-Box p-value).
    """
    UC = require_uc()
    rho = static["rho1"]; sig = static["sig1"]
    ar = noise == "ar1"
    ns = 7 if ar else 6
    dts = np.diff(t)

    def f(x, k):
        dt = dts[k - 1]
        th, om = rk4(x, dt)
        out = np.r_[th, om, x[2:6]]
        if ar:
            out = np.r_[out, rho ** (dt / 0.01) * x[6]]
        return out

    h = (lambda x, _k: np.array([x[1] + x[5] + x[6]])) if ar else (lambda x, _k: np.array([x[1] + x[5]]))  # noqa: E731
    m0 = [x0["th_a"], x0["om_a"], x0["w0"], max(x0["gam"], 1e-4), 0.0, static["b1"]] + ([0.0] if ar else [])
    sd0 = [0.02, 0.02, 0.02 * x0["w0"], 0.005, 0.02, 0.003] + ([sig] if ar else [])
    Q = np.zeros((len(t) - 1, ns, ns))
    Q[:, 0, 0] = Q[:, 1, 1] = 1e-12             # almost no process noise (the model is assumed right)
    if ar:
        Q[:, 6, 6] = sig ** 2 * (1 - rho ** (2 * dts / 0.01))
    R = np.array([[1e-10]]) if ar else np.array([[sig ** 2]])
    kw = dict(initial_mean=np.array(m0), initial_covariance=np.diag(np.square(sd0)), transition=f, measurement=h,
              process_covariance=Q, observation_covariance=R)
    t0 = time.perf_counter()
    if method == "ukf":
        r = UC.unscented_kalman_filter(y[1:, None], **kw)
    elif method == "ekf":
        Hm = np.zeros((1, ns)); Hm[0, 1] = Hm[0, 5] = 1
        if ar:
            Hm[0, 6] = 1
        r = UC.extended_kalman_filter(y[1:, None], transition_jacobian=lambda x, k: num_jac(lambda z: f(z, k), x),
                                      measurement_jacobian=lambda x, _k: Hm, **kw)
    else:
        raise ValueError(f"method must be 'ukf' or 'ekf', not {method!r}")
    sec = time.perf_counter() - t0
    xf, Pf = r["filtered"][-1], r["filtered_covariance"][-1]
    res = r["predicted_observation"][:, 0] - y[1:]
    S = r["predicted_observation_covariance"][:, 0, 0]
    out = dict(w0=float(xf[2]), sd_w0=float(math.sqrt(Pf[2, 2])), sec=sec, **innovation_stats(res, S))
    if diagnostics and hasattr(UC, "filter_diagnostics"):
        dg = UC.filter_diagnostics(r, y[1:, None], max_lag=10)
        out.update(pkg_nis=float(dg["mean_nis_per_dimension"]), pkg_ac1=float(dg["autocorrelation"][0, 0]),
                   lb_p=float(dg["ljung_box_pvalue"][0]))
    return out


def period_from_w0(w0, sd_w0):
    """Small-amplitude period T0 = 2 pi / w0 and its sigma."""
    return 2 * math.pi / w0, 2 * math.pi / w0 ** 2 * sd_w0
