"""numpy-only engine: independent hinge pendulums under gravity (RK4).

Used for tests of the RunManager loop and the adapter contract without any
physics engine installed.
"""
from __future__ import annotations

import math

from .. import units as u
from .base import EngineAdapter, State


class DummyEngine(EngineAdapter):
    def __init__(self, dt: float = 1.0 * u.ms, gravity: float = u.g0) -> None:
        self.dt = dt
        self.gravity = gravity
        self._joints = {}
        self._tau: dict[str, float] = {}
        self._state: State | None = None

    def load(self, body) -> None:
        self._joints = {j.name: j for j in body.joints}

    def reset(self, initial):
        q = {n: initial.get(n, (0.0, 0.0))[0] for n in self._joints}
        qd = {n: initial.get(n, (0.0, 0.0))[1] for n in self._joints}
        self._tau = {n: 0.0 for n in self._joints}
        self._state = State(0.0, q, qd)
        return self._state

    def apply(self, torques):
        for n, tau in torques.items():
            if n not in self._joints:
                raise KeyError(f"unknown joint {n!r}")
            self._tau[n] = tau

    def _acc(self, name: str, q: float) -> float:
        j = self._joints[name]
        i = j.moment_of_inertia()
        return (-j.mass * self.gravity * j.length * math.sin(q) + self._tau[name]) / i

    def step(self):
        s = self._state
        h = self.dt
        q, qd = {}, {}
        for n in self._joints:
            x, v = s.q[n], s.qd[n]
            k1x, k1v = v, self._acc(n, x)
            k2x, k2v = v + 0.5 * h * k1v, self._acc(n, x + 0.5 * h * k1x)
            k3x, k3v = v + 0.5 * h * k2v, self._acc(n, x + 0.5 * h * k2x)
            k4x, k4v = v + h * k3v, self._acc(n, x + h * k3x)
            q[n] = x + h / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
            qd[n] = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        self._state = State(s.t + h, q, qd)
        return self._state
