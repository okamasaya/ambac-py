"""Engine adapters. The core talks to engines only through EngineAdapter."""
from __future__ import annotations

from .base import EngineAdapter, State
from .dummy import DummyEngine

_REGISTRY = {"dummy": DummyEngine}


def _mujoco_engine():
    from .mujoco import MujocoEngine   # imported only when asked for (mujoco is an optional extra)
    return MujocoEngine


_LAZY = {"mujoco": _mujoco_engine}


def make(name: str, **kwargs) -> EngineAdapter:
    try:
        cls = _REGISTRY[name] if name in _REGISTRY else _LAZY[name]()
    except KeyError:
        raise ValueError(f"unknown engine {name!r}; available: {sorted(_REGISTRY) + sorted(_LAZY)}") from None
    return cls(**kwargs)


__all__ = ["EngineAdapter", "State", "DummyEngine", "make"]
