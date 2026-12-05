"""Limits: the counterpart of Geant4's PhysicsList.

The user registers the limits (torque, speed, braking, ...) that bound a
learned policy. M0 holds joint torque and speed limits and reports the margin
to each limit. M1 adds the stopping reserve (how much angle to keep so the
joint can still stop, stage 36) and end-stop models. Allocation of braking
between body parts is in ambac_py.braking.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class JointLimit:
    joint: str
    torque: float        # N m, absolute limit
    speed: float         # rad/s, absolute limit

    def margin(self, torque: float, speed: float) -> float:
        """Smallest remaining fraction of the limits (1 = idle, 0 = at a limit, <0 = beyond)."""
        return min(1.0 - abs(torque) / self.torque, 1.0 - abs(speed) / self.speed)


class LimitList:
    """User class: register limits in construct_limits()."""

    def __init__(self) -> None:
        self._limits: dict[str, JointLimit] = {}
        self.construct_limits()

    def construct_limits(self) -> None:  # override
        """Register limits with self.add(...). Default: none."""

    def add(self, limit: JointLimit) -> None:
        if limit.joint in self._limits:
            raise ValueError(f"limit for joint {limit.joint!r} registered twice")
        self._limits[limit.joint] = limit

    def get(self, joint: str) -> JointLimit | None:
        return self._limits.get(joint)

    def __iter__(self):
        return iter(self._limits.values())

    def __len__(self) -> int:
        return len(self._limits)


# ---- Stopping margin and end stops (stage 36, docs/31 of simulation_AMBAC) -----------------------
# Extracted from sims/field36_beyond.py with the same arithmetic (bit-identical).
# I: effective inertia of the joint [kg m^2], tau: torque limit [N m], s: margin to the range end [rad],
# td: delay (sensing + decision + servo) [s], kb: fraction of tau used for braking.

def omega_c(I, tau, s, kb=1.0):
    """Fastest speed [rad/s] that the servo alone can stop within the margin s (no delay)."""
    return float(np.sqrt(2 * kb * tau * s / I))


def theta_m(w, I, tau, td, kb=1.0):
    """Angle to keep in reserve [rad]: travel during the delay + full-torque braking angle.

    theta_m = w td + I w^2 / (2 kb tau)
    """
    return w * td + I * w * w / (2 * kb * tau)


def stop_reserve(w, distance, I, tau, td, kb=1.0):
    """Remaining angle [rad] after stopping from speed w with `distance` left to the range end (< 0: hits the end)."""
    return distance - theta_m(w, I, tau, td, kb)


STOPPER_KINDS = ("hard", "lin", "quad", "fuse", "lig35")


class Stopper:
    """End stop beyond the range end (q > 0 is past the start of the stop).

    The stop is sized so that a joint arriving at 2 omega_c, with the servo braking at full torque,
    stops exactly within the stroke s: absorbed energy E = 3 tau s.
      fuse : constant slip torque E / s (a release, like a saturating servo)
      lin  : linear spring 2E / s^2
      quad : quadratic spring 3E / s^3 (ligament-like)
      lig35: the knee ligament of stage 35 (k 8000 N m/rad^2, c 20 N m s/rad, s 20 deg, tau 250,
             omega_c 18.7 rad/s) normalised and transferred to this joint
      hard : no spring (the engine's hard limit takes over)
    """

    # stage 35 knee ligament, normalised (kept as in the original script)
    _LIG35_S = np.radians(20.0)

    def __init__(self, kind, I, tau, s):
        if kind not in STOPPER_KINDS:
            raise ValueError(f"kind must be one of {STOPPER_KINDS}, not {kind!r}")
        self.kind, self.I, self.tau, self.s = kind, I, tau, s
        self.params = self.design(kind, I, tau, s)

    @staticmethod
    def design(kind, I, tau, s):
        E = 3 * tau * s
        if kind == "fuse":
            return dict(tf=E / s)                   # constant 3 tau
        if kind == "lin":
            return dict(k=2 * E / s**2)             # 6 tau at full stroke
        if kind == "quad":
            return dict(k=3 * E / s**3)             # 9 tau at full stroke
        if kind == "lig35":
            S_REF = Stopper._LIG35_S
            kn = 8000.0 * S_REF**2 / 250.0; cn = 20.0 * 18.70 / 250.0
            wc = omega_c(I, tau, s)
            return dict(k=kn * tau / s**2, c=cn * tau / wc)
        return {}

    def torque(self, q, v):
        """Torque [N m] of the stop at penetration q [rad] (> 0 inside the stop) and speed v [rad/s]."""
        p = self.params; kind = self.kind
        ts = 0.0
        if kind != "hard" and q > 0:
            if kind == "fuse":
                ts = -p["tf"] if v > 0 else 0.0
            elif kind in ("lin",):
                ts = -p["k"] * q
            elif kind == "quad":
                ts = -p["k"] * q * q
            elif kind == "lig35":
                ts = -(p["k"] * q * q + p["c"] * max(v, 0.0))
        return ts
