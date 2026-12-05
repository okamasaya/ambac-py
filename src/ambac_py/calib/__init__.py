"""Calibration and estimation: thin, engine-independent layer over UC-AutoMaiL.

UC-AutoMaiL is the reference implementation of the filters (EKF, UKF,
diagnostics). It is an optional dependency: install with ``pip install
ambac-py[ml]``. Importing this package does not import UC-AutoMaiL; the first
call that needs it does.
"""
from __future__ import annotations

from .diagnostics import innovation_stats
from .filters import num_jac, require_uc
from .kinfit import kinematic_fit, sequential_fit

__all__ = ["innovation_stats", "kinematic_fit", "num_jac", "require_uc", "sequential_fit"]
