"""Engine adapters. The core talks to engines only through EngineAdapter."""
from __future__ import annotations

from .base import EngineAdapter, State
from .dummy import DummyEngine

_REGISTRY = {"dummy": DummyEngine}


def make(name: str, **kwargs) -> EngineAdapter:
    try:
        cls = _REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown engine {name!r}; available: {sorted(_REGISTRY)}") from None
    return cls(**kwargs)


__all__ = ["EngineAdapter", "State", "DummyEngine", "make"]
