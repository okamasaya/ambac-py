"""Body description: the counterpart of Geant4's DetectorConstruction."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Joint:
    """One hinge joint with the link it moves.

    name        : joint name
    mass        : kg, mass of the moved link
    length      : m, distance from the joint to the link's centre of mass
    inertia     : kg m^2 about the joint; None = point mass (mass * length^2)
    parent      : name of the joint whose link carries this joint (None: attached to the ground)
    link_length : m, distance from this joint to the joints it carries (needed if it has children)
    lo, hi      : rad, range ends (None: unlimited)
    """

    name: str
    mass: float
    length: float
    inertia: float | None = None
    parent: str | None = None
    link_length: float | None = None
    lo: float | None = None
    hi: float | None = None

    def moment_of_inertia(self) -> float:
        """About the joint axis."""
        if self.inertia is not None:
            return self.inertia
        return self.mass * self.length**2

    def inertia_com(self) -> float:
        """About the link's centre of mass (parallel-axis theorem)."""
        return self.moment_of_inertia() - self.mass * self.length**2


@dataclass
class Body:
    name: str
    joints: list[Joint] = field(default_factory=list)
    source: str | None = None  # optional path to MJCF / URDF

    def joint(self, name: str) -> Joint:
        for j in self.joints:
            if j.name == name:
                return j
        raise KeyError(f"no joint named {name!r} in body {self.name!r}")

    @property
    def names(self) -> tuple:
        return tuple(j.name for j in self.joints)

    def chain(self, name: str) -> list[str]:
        """Joints from the ground to `name` (inclusive), checking parents exist and there is no loop."""
        out, cur, seen = [], name, set()
        while cur is not None:
            if cur in seen:
                raise ValueError(f"joint parents form a loop at {cur!r}")
            seen.add(cur)
            j = self.joint(cur)
            out.append(cur)
            if j.parent is not None and self.joint(j.parent).link_length is None:
                raise ValueError(f"joint {j.parent!r} carries {cur!r} but has no link_length")
            cur = j.parent
        return out[::-1]


class BodyConstruction(ABC):
    """User class: build the body (from code, MJCF or URDF)."""

    @abstractmethod
    def construct(self) -> Body:
        """Return the assembled body."""
