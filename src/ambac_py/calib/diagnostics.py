"""Filter consistency computed by hand (cross-check for UC-AutoMaiL's filter_diagnostics)."""
from __future__ import annotations

import numpy as np


def innovation_stats(residual, innovation_variance):
    """NIS (mean squared normalised innovation, 1 is ideal) and lag-1 autocorrelation (0 if white).

    residual: predicted observation - observation (1-D), innovation_variance: its predicted variance.
    """
    u = np.asarray(residual) / np.sqrt(np.asarray(innovation_variance))
    return dict(nis=float(np.mean(u ** 2)), ac1=float(np.corrcoef(u[:-1], u[1:])[0, 1]))
