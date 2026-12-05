"""numpy-only engine: planar trees of hinge joints under gravity (RK4).

Every joint turns about the same axis (out of the plane); a joint with ``parent`` sits at the end of
its parent's link (``link_length``). Joints without a parent hang from the ground, each its own chain,
so a body of independent pendulums (the M0 test) still works. q = 0 hangs straight down.

The full dynamics are closed form (Jacobians of the link centres of mass), so the adapter offers every
capability of the contract and the core can be tested with a coupled arm (the whip effect) without
any physics engine installed.
"""
from __future__ import annotations

import numpy as np

from .. import units as u
from .base import EngineAdapter, State


class DummyEngine(EngineAdapter):
    capabilities = frozenset({"dynamics", "passive", "snapshot", "clone"})

    def __init__(self, dt: float = 1.0 * u.ms, gravity: float = u.g0) -> None:
        self.dt = dt
        self.gravity = gravity
        self.names = ()
        self._body = None
        self._passive = None
        self._t = 0.0
        self._q = self._qd = self._tau = np.zeros(0)

    # ---- model ----------------------------------------------------------------------------
    def load(self, body) -> None:
        self._body = body
        self.names = tuple(j.name for j in body.joints)
        n = len(self.names)
        idx = {nm: i for i, nm in enumerate(self.names)}
        self._m = np.array([j.mass for j in body.joints], float)
        self._c = np.array([j.length for j in body.joints], float)
        self._Ic = np.array([j.inertia_com() for j in body.joints], float)
        self._L = np.array([0.0 if j.link_length is None else j.link_length for j in body.joints], float)
        self._chain = [[idx[k] for k in body.chain(nm)] for nm in self.names]   # ground -> joint
        A = np.zeros((n, n))                    # A[i, j] = 1 if joint j is on the chain of link i
        for i, ch in enumerate(self._chain):
            A[i, ch] = 1.0
        self._A = A
        self._t = 0.0
        self._q, self._qd, self._tau = np.zeros(n), np.zeros(n), np.zeros(n)

    def _kin(self, q, qd):
        """Jacobians J (n_links, 2, n) of the link centres, and their velocity-product accelerations."""
        n = len(q)
        phi = self._A @ q                       # absolute angle of each link
        phid = self._A @ qd
        uu = np.stack([np.sin(phi), -np.cos(phi)], 1)        # unit vector along each link
        up = np.stack([np.cos(phi), np.sin(phi)], 1)         # d u / d phi
        J = np.zeros((n, 2, n))
        acc = np.zeros((n, 2))
        for i, ch in enumerate(self._chain):
            # lever of each joint on the chain: links from that joint to i
            for a, j in enumerate(ch):
                col = self._c[i] * up[i]
                for k in ch[a:-1]:
                    col = col + self._L[k] * up[k]
                J[i, :, j] = col
            acc[i] = -self._c[i] * uu[i] * phid[i] ** 2
            for k in ch[:-1]:
                acc[i] -= self._L[k] * uu[k] * phid[k] ** 2
        return J, acc

    def _M(self, q):
        J, _ = self._kin(q, np.zeros_like(q))
        return np.einsum("i,iaj,iak->jk", self._m, J, J) + (self._A.T * self._Ic) @ self._A

    def _h(self, q, qd):
        J, acc = self._kin(q, qd)
        cor = np.einsum("i,iaj,ia->j", self._m, J, acc)
        grav = self.gravity * np.einsum("i,ij->j", self._m, J[:, 1, :])
        return cor + grav

    def _qdd(self, q, qd, tau):
        return np.linalg.solve(self._M(q), tau - self._h(q, qd))

    # ---- contract -------------------------------------------------------------------------
    def reset(self, initial) -> State:
        initial = initial or {}
        for k in initial:
            if k not in self.names:
                raise KeyError(f"unknown joint {k!r}")
        self._q = np.array([initial.get(nm, (0.0, 0.0))[0] for nm in self.names], float)
        self._qd = np.array([initial.get(nm, (0.0, 0.0))[1] for nm in self.names], float)
        self._tau = np.zeros(len(self.names))
        self._t = 0.0
        return self.state()

    def state(self) -> State:
        return State(self._t, self.names, self._q.copy(), self._qd.copy())

    def apply(self, torques) -> None:
        self._tau = self.torque_vector(torques)

    def step(self, n: int = 1) -> State:
        h = self.dt
        for _ in range(n):
            q, v = self._q, self._qd
            tau = self._tau if self._passive is None else self._tau + np.asarray(self._passive(q, v), float)
            k1x, k1v = v, self._qdd(q, v, tau)
            k2x, k2v = v + 0.5 * h * k1v, self._qdd(q + 0.5 * h * k1x, v + 0.5 * h * k1v, tau)
            k3x, k3v = v + 0.5 * h * k2v, self._qdd(q + 0.5 * h * k2x, v + 0.5 * h * k2v, tau)
            k4x, k4v = v + h * k3v, self._qdd(q + h * k3x, v + h * k3v, tau)
            self._q = q + h / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
            self._qd = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            self._t += h
        return self.state()

    def mass_matrix(self) -> np.ndarray:
        return self._M(self._q)

    def bias(self) -> np.ndarray:
        return self._h(self._q, self._qd)

    def set_passive(self, fn) -> None:
        self._passive = fn

    def snapshot(self):
        return (self._t, self._q.copy(), self._qd.copy(), self._tau.copy())

    def restore(self, snap) -> State:
        t, q, qd, tau = snap
        self._t, self._q, self._qd, self._tau = t, q.copy(), qd.copy(), tau.copy()
        return self.state()

    def clone(self) -> DummyEngine:
        e = DummyEngine(self.dt, self.gravity)
        e.load(self._body)
        e.restore(self.snapshot())
        e._passive = self._passive
        return e

    def energy(self) -> float:
        """Kinetic + potential energy [J] (for tests; not part of the contract)."""
        T = 0.5 * self._qd @ self._M(self._q) @ self._qd
        # height of each centre of mass: integrate the vertical Jacobian along the chain
        phi = self._A @ self._q
        y = np.zeros(len(self._q))
        for i, ch in enumerate(self._chain):
            y[i] = -self._c[i] * np.cos(phi[i]) - sum(self._L[k] * np.cos(phi[k]) for k in ch[:-1])
        return float(T + self.gravity * self._m @ y)
