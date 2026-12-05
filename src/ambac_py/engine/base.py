"""Adapter contract between the core and a physics engine (milestone M2).

An adapter loads a Body, reads and writes the state, applies joint torques
and advances time. MuJoCo, ROS2, Unity, UE5 and Maya adapters implement the
same contract; the core never imports an engine directly.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class State:
    t: float                         # s
    q: dict[str, float]              # rad
    qd: dict[str, float]             # rad/s


class EngineAdapter(ABC):
    dt: float

    @abstractmethod
    def load(self, body) -> None: ...

    @abstractmethod
    def reset(self, initial: dict[str, tuple[float, float]]) -> State: ...

    @abstractmethod
    def apply(self, torques: dict[str, float]) -> None: ...

    @abstractmethod
    def step(self) -> State: ...
