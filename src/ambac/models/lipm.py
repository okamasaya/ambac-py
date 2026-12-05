"""Linear inverted pendulum (LIPM) centre-of-mass estimators, one call per control step.

Extracted from simulation_AMBAC: the hand-written Kalman filter of
sims/field21_walk.py (Estimator, type "lipm", stages 25-26) and the
UC-AutoMaiL version of sims/field30_uc_automail.py (stage 30). The arithmetic
is kept identical so that results reproduce bit for bit.

Model per horizontal axis: c'' = w (c - p), w = omega^2, p = measured centre of pressure.
Measurement: c_kin, the centre of mass from joint-angle kinematics.
"""
from __future__ import annotations

import time

import numpy as np

from ..calib.filters import require_uc


class LipmKF:
    """Hand-written 2-state (c, v) Kalman filter per axis (stage 25 "lipm")."""

    def __init__(self, om, sw=1.0, sr=0.005):
        self.om = om; self.sw = sw; self.sr = sr
        self.x = None; self.Pk = None

    def step(self, ck, p, dt):
        """ck: kinematic CoM (2,), p: centre of pressure (2,) or None, dt: step [s]. Returns (c, v)."""
        if self.x is None:
            self.x = [np.array([ck[a], 0.0]) for a in range(2)]; self.Pk = [np.diag([1e-4, 1e-2]) for _ in range(2)]
        om2 = self.om ** 2
        A = np.array([[1, dt], [om2 * dt, 1]]); Bv = np.array([0, -om2 * dt]); u = p if p is not None else None
        Gm = np.array([dt * dt / 2, dt]); Qk = np.outer(Gm, Gm) * self.sw ** 2; Rk = self.sr ** 2
        out_c, out_v = np.zeros(2), np.zeros(2)
        for a in range(2):
            x, Pk = self.x[a], self.Pk[a]
            x = A @ x + (Bv * u[a] if u is not None else np.array([0, om2 * dt * 0]))
            if u is None:
                x = np.array([x[0], x[1]])
            Pk = A @ Pk @ A.T + Qk
            S = Pk[0, 0] + Rk; K = Pk[:, 0] / S
            x = x + K * (ck[a] - x[0]); Pk = Pk - np.outer(K, Pk[0, :])
            self.x[a], self.Pk[a] = x, Pk
            out_c[a], out_v[a] = x
        return out_c, out_v


class LipmUC:
    """4-state (c_x, v_x, c_y, v_y) LIPM filter through UC-AutoMaiL (stage 30).

    method: "ekf" or "ukf". aug=True adds w = omega^2 as a 5th state (unknown CoM height).
    Each step calls the batch filter on one observation, starting from the previous posterior.
    """

    def __init__(self, om, method="ekf", aug=False, sw=1.0, sr=0.005, sw_w=0.05, w_sd=0.3):
        if method not in ("ekf", "ukf"):
            raise ValueError(f"method must be 'ekf' or 'ukf', not {method!r}")
        self.om = om; self.method = method; self.aug = aug
        self.sw = sw; self.sr = sr; self.sw_w = sw_w; self.w_sd = w_sd
        self.x = None; self.Pk = None
        self.calls = 0; self.call_s = 0.0

    def step(self, ck, p, dt):
        """ck: kinematic CoM (2,), p: centre of pressure (2,) or None (then p = 0). Returns (c, v)."""
        UC = require_uc()
        p = np.zeros(2) if p is None else p
        aug = self.aug
        ns = 5 if aug else 4
        om2 = self.om ** 2
        Rk = self.sr ** 2
        Gm = np.array([dt * dt / 2, dt]); q2 = np.outer(Gm, Gm) * self.sw ** 2
        Q = np.zeros((ns, ns)); Q[0:2, 0:2] = q2; Q[2:4, 2:4] = q2
        if aug:
            Q[4, 4] = (self.sw_w * om2) ** 2 * dt      # w: random walk of sw_w (5 %) per sqrt(s)
        if self.x is None:
            x0 = [ck[0], 0.0, ck[1], 0.0] + ([om2] if aug else [])
            P0 = np.diag([1e-4, 1e-2, 1e-4, 1e-2] + ([(self.w_sd * om2) ** 2] if aug else []))
            self.x, self.Pk = np.array(x0), P0

        def f(x, _k):
            w = x[4] if aug else om2
            return np.r_[x[0] + dt * x[1], x[1] + dt * w * (x[0] - p[0]),
                         x[2] + dt * x[3], x[3] + dt * w * (x[2] - p[1]), x[4:]]

        def F(x, _k):
            w = x[4] if aug else om2
            J = np.eye(ns); J[0, 1] = J[2, 3] = dt; J[1, 0] = J[3, 2] = dt * w
            if aug:
                J[1, 4] = dt * (x[0] - p[0]); J[3, 4] = dt * (x[2] - p[1])
            return J

        Hm = np.zeros((2, ns)); Hm[0, 0] = Hm[1, 2] = 1.0
        h = lambda x, _k: Hm @ x       # noqa: E731
        Hj = lambda x, _k: Hm          # noqa: E731
        t0 = time.perf_counter()
        if self.method == "ekf":
            r = UC.extended_kalman_filter(ck[None, :], initial_mean=self.x, initial_covariance=self.Pk, transition=f,
                                          transition_jacobian=F, measurement=h, measurement_jacobian=Hj,
                                          process_covariance=Q, observation_covariance=np.eye(2) * Rk)
        else:
            r = UC.unscented_kalman_filter(ck[None, :], initial_mean=self.x, initial_covariance=self.Pk, transition=f,
                                           measurement=h, process_covariance=Q, observation_covariance=np.eye(2) * Rk)
        self.call_s += time.perf_counter() - t0; self.calls += 1
        self.x, self.Pk = r["filtered"][0], r["filtered_covariance"][0]
        return self.x[[0, 2]], self.x[[1, 3]]

    def sd(self):
        """Filter sigma of (c_x, c_y, v_x, v_y)."""
        return np.sqrt(np.diag(self.Pk)[[0, 2, 1, 3]])
