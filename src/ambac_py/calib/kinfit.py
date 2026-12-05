"""Kinematic fit: calibration by a constrained least-squares fit, in the style of HEP kinematic fits.

Measured quantities are moved within their errors so that a physical constraint
holds; the fit returns the parameters, their covariance and the chi^2, so that
the error estimate can be checked with pulls. A sequential update adds one data
block at a time, using the previous estimate and covariance as a prior (the
same form as a Kalman filter).

Generalised from sims/field04c_kinfit.py (simulation_AMBAC, stage 4). With the
same inputs the result is bit-identical to the original.

Problem layout
  theta : n_par global parameters (e.g. masses, inertia scale, gyro bias)
  blocks: data blocks (e.g. one motion loop each). Each block has measured values
          `meas` of shape (n, d) with error sigma_meas; the fit moves them to Q.
  chi^2 = sum ((Q - meas) / sigma_meas)^2 + sum constraint(Q, theta, block)^2 (+ prior)
  constraint(Q, theta, block) returns residuals already divided by their errors.
  constraint_pattern(n) lists, for each constraint residual of a block with n
  samples, the flat indices of Q it depends on (it may also depend on all of theta).
"""
from __future__ import annotations

import numpy as np


def kinematic_fit(blocks, *, x0, constraint, constraint_pattern, sigma_meas, bounds, x_scale, prior=None,
                  meas_key="meas", xtol=1e-12, ftol=1e-12, max_nfev=2000):
    """Fit theta and the moved measurements Q of every block.

    blocks : list of dicts, each with blocks[k][meas_key] of shape (n_k, d)
    x0     : initial theta (n_par,)
    bounds : (lo, hi) for theta
    x_scale: typical scale of theta (n_par,); Q uses sigma_meas
    prior  : (mean, cov) on theta, for the sequential update
    Returns dict(x=theta, cov (n_par x n_par), chi2, ndf, nfev, Q=list of fitted (n_k, d)).
    """
    from scipy import sparse
    from scipy.optimize import least_squares
    from scipy.sparse.linalg import splu

    x0 = np.asarray(x0, float)
    npar = len(x0)
    shapes = [np.asarray(b[meas_key]).shape for b in blocks]
    sizes = [int(np.prod(sh)) for sh in shapes]
    nQ = sum(sizes)
    offs = np.cumsum([0] + sizes)
    X0 = np.r_[x0, np.concatenate([np.asarray(b[meas_key]).ravel() for b in blocks])]
    if prior is not None:
        Lp = np.linalg.cholesky(np.linalg.inv(prior[1]))   # (x - mu)^T C^-1 (x - mu) = |Lp^T (x - mu)|^2

    def resid(X):
        th = X[:npar]
        out = []
        for k, b in enumerate(blocks):
            Q = X[npar + offs[k]: npar + offs[k + 1]].reshape(shapes[k])
            out.append(((Q - b[meas_key]) / sigma_meas).ravel())
            out.append(constraint(Q, th, b))
        if prior is not None:
            out.append(Lp.T @ (X[:npar] - prior[0]))
        return np.concatenate(out)

    # sparsity of the Jacobian: a measurement residual depends on its own Q only,
    # a constraint residual on the listed Q and on all of theta
    rows, cols = [], []
    r0 = 0
    for k, sh in enumerate(shapes):
        base = npar + offs[k]
        for j in range(sizes[k]):
            rows.append(r0 + j); cols.append(base + j)
        r0 += sizes[k]
        pat = constraint_pattern(sh[0])
        for i, deps in enumerate(pat):
            for jj in range(npar):
                rows.append(r0 + i); cols.append(jj)
            for c in deps:
                rows.append(r0 + i); cols.append(base + c)
        r0 += len(pat)
    if prior is not None:
        for i in range(npar):
            for jj in range(npar):
                rows.append(r0 + i); cols.append(jj)
        r0 += npar
    S = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(r0, npar + nQ)).tocsr()
    lo = np.r_[bounds[0], np.full(nQ, -np.inf)]
    hi = np.r_[bounds[1], np.full(nQ, np.inf)]
    sol = least_squares(resid, X0, jac_sparsity=S, bounds=(lo, hi), x_scale=np.r_[x_scale, np.full(nQ, sigma_meas)],
                        method="trf", tr_solver="lsmr", xtol=xtol, ftol=ftol, max_nfev=max_nfev)
    J = sparse.csc_matrix(sol.jac)
    H = (J.T @ J).tocsc()
    lu = splu(H)
    Einv = lu.solve(np.eye(H.shape[0])[:, :npar])
    cov = Einv[:npar]
    cov = (cov + cov.T) / 2
    chi2 = float(2 * sol.cost)
    ndf = r0 - (npar + nQ)
    Qs = [sol.x[npar + offs[k]: npar + offs[k + 1]].reshape(shapes[k]) for k in range(len(blocks))]
    return dict(x=sol.x[:npar], cov=cov, chi2=chi2, ndf=int(ndf), nfev=sol.nfev, Q=Qs)


def sequential_fit(blocks, *, x0, **kw):
    """Add blocks one at a time; each fit uses the previous estimate and covariance as its prior."""
    out = []; prior = None; x = x0
    for k in range(len(blocks)):
        f = kinematic_fit([blocks[k]], x0=x, prior=prior, **kw)
        prior = (f["x"], f["cov"]); x = f["x"]
        out.append(f)
    return out
