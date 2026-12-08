"""Adapter contract between the core and a physics engine (milestone M2).

An adapter loads a Body, reads and writes the state, applies joint torques and advances time.
MuJoCo, ROS2, Unity, UE5 and Maya adapters implement the same contract; the core never imports
an engine directly. ``ambac_py.engine.contract.check_adapter`` runs the same conformance checks on
any adapter.

Conventions (all adapters):

* Joint order is ``adapter.names`` (the order of ``body.joints``). Vectors are numpy arrays in that
  order; dicts keyed by joint name are accepted where noted.
* Units are SI (rad, rad/s, N m, kg m^2, s), as in ``ambac_py.units``.
* Dynamics: ``M(q) qdd + h(q, qd) = tau + tau_passive``. ``h`` holds gravity, Coriolis and centrifugal
  terms (MuJoCo's ``qfrc_bias``).
* Time: ``dt`` is the physics step. ``step(n)`` advances ``n`` physics steps with the applied torque
  held (zero-order hold); a 1 kHz controller on a 0.1 ms engine calls ``step(10)``.
* The passive torque callback (end stops, ligaments) is evaluated at every physics step, so stiff
  end stops are integrated at the engine's rate, not the controller's.

Required: ``load``, ``reset``, ``state``, ``apply``, ``step``.
Optional (listed in ``capabilities``): ``mass_matrix`` and ``bias`` ("dynamics"), ``set_passive``
("passive"), ``snapshot``/``restore`` ("snapshot"), ``clone`` ("clone"), ``root_pose`` ("floating_base": the model's free root body, outside the joint vectors).
The braking allocator needs
"dynamics"; the engine look-ahead needs "clone" (or "snapshot").
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

CAPABILITIES = ("dynamics", "passive", "snapshot", "clone", "floating_base")


@dataclass
class State:
    t: float                 # s
    names: tuple             # joint order
    q: np.ndarray            # rad
    qd: np.ndarray           # rad/s

    def index(self, name: str) -> int:
        return self.names.index(name)

    def angle(self, name: str) -> float:
        return float(self.q[self.index(name)])

    def speed(self, name: str) -> float:
        return float(self.qd[self.index(name)])

    def as_dict(self) -> dict[str, tuple[float, float]]:
        """{joint: (angle, speed)}, the form reset() accepts."""
        return {n: (float(a), float(b)) for n, a, b in zip(self.names, self.q, self.qd)}


class EngineAdapter(ABC):
    """Base class of every engine adapter. Subclasses set ``dt`` and ``names`` in ``load``."""

    dt: float
    names: tuple = ()
    capabilities: frozenset = frozenset()

    # ---- required ---------------------------------------------------------------------------
    @abstractmethod
    def load(self, body) -> None:
        """Build the engine model from a Body (or from body.source: MJCF / URDF)."""

    @abstractmethod
    def reset(self, initial) -> State:
        """Set the state. ``initial``: {joint: (angle, speed)} (missing joints: 0, 0). Torques -> 0."""

    @abstractmethod
    def state(self) -> State:
        """Current state, without advancing time."""

    @abstractmethod
    def apply(self, torques) -> None:
        """Set the joint torques held until the next apply(): array in ``names`` order or a dict."""

    @abstractmethod
    def step(self, n: int = 1) -> State:
        """Advance n physics steps with the applied torque held; return the new state."""

    # ---- optional ---------------------------------------------------------------------------
    def mass_matrix(self) -> np.ndarray:
        """M(q) at the current state, (n, n)."""
        raise NotImplementedError(f"{type(self).__name__} has no 'dynamics' capability")

    def bias(self) -> np.ndarray:
        """h(q, qd) at the current state: gravity + Coriolis + centrifugal, (n,)."""
        raise NotImplementedError(f"{type(self).__name__} has no 'dynamics' capability")

    def set_passive(self, fn) -> None:
        """Register fn(q, qd) -> torques (n,), added at every physics step (None removes it)."""
        raise NotImplementedError(f"{type(self).__name__} has no 'passive' capability")

    def snapshot(self):
        """An opaque copy of the full state (time, q, qd, applied torque)."""
        raise NotImplementedError(f"{type(self).__name__} has no 'snapshot' capability")

    def restore(self, snap) -> State:
        raise NotImplementedError(f"{type(self).__name__} has no 'snapshot' capability")

    def clone(self) -> EngineAdapter:
        """An independent engine with the same model, state, torque and passive callback."""
        raise NotImplementedError(f"{type(self).__name__} has no 'clone' capability")

    def root_pose(self):
        """(position [m] (3,), orientation quaternion [x, y, z, w]) of the free root body, world frame."""
        raise NotImplementedError(f"{type(self).__name__} has no 'floating_base' capability")

    # ---- helpers ----------------------------------------------------------------------------
    def torque_vector(self, torques) -> np.ndarray:
        """Turn a dict or an array into an array in ``names`` order (unknown names raise KeyError)."""
        if isinstance(torques, dict):
            out = np.zeros(len(self.names))
            for k, v in torques.items():
                if k not in self.names:
                    raise KeyError(f"unknown joint {k!r}")
                out[self.names.index(k)] = v
            return out
        out = np.asarray(torques, float)
        if out.shape != (len(self.names),):
            raise ValueError(f"torque vector must have shape ({len(self.names)},), not {out.shape}")
        return out.copy()

    def has(self, capability: str) -> bool:
        return capability in self.capabilities
