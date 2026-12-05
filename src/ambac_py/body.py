"""Body description: the counterpart of Geant4's DetectorConstruction."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Joint:
    """One joint with the link it moves (M0: a single-axis hinge)."""

    name: str
    mass: float          # kg, mass of the moved link
    length: float        # m, distance from joint to the link's centre of mass
    inertia: float | None = None  # kg m^2 about the joint; None = point mass

    def moment_of_inertia(self) -> float:
        if self.inertia is not None:
            return self.inertia
        return self.mass * self.length**2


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


class BodyConstruction(ABC):
    """User class: build the body (from code, MJCF or URDF)."""

    @abstractmethod
    def construct(self) -> Body:
        """Return the assembled body."""
