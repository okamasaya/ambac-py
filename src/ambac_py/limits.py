"""Limits: the counterpart of Geant4's PhysicsList.

The user registers the limits (torque, speed, braking, ...) that bound a
learned policy. M0 holds joint torque and speed limits and reports the margin
to each limit; braking allocation comes in M1.
"""
from __future__ import annotations

from dataclasses import dataclass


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
