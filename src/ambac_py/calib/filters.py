"""Helpers shared by the filters."""
from __future__ import annotations

import numpy as np


def require_uc():
    """Import UC-AutoMaiL, with a clear message if the optional extra is missing."""
    try:
        import uc_automail
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("this feature needs UC-AutoMaiL: pip install 'ambac-py[ml]'") from e
    return uc_automail


def num_jac(fun, x, eps=1e-7):
    """Forward-difference Jacobian of fun at x (step eps * max(1, |x_j|)).

    Same arithmetic as sims/bangai02_uc_ukf.py in simulation_AMBAC, so results
    are bit-identical.
    """
    f0 = fun(x)
    J = np.empty((len(f0), len(x)))
    for j in range(len(x)):
        dx = np.zeros(len(x))
        dx[j] = eps * max(1.0, abs(x[j]))
        J[:, j] = (fun(x + dx) - f0) / dx[j]
    return J
