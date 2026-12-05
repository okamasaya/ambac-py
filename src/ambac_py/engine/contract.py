"""Conformance checks for engine adapters (milestone M2).

Every adapter (dummy, MuJoCo, later ROS2 / Unity bridges) must pass the same checks:

    from ambac_py.engine.contract import check_adapter
    report = check_adapter(lambda: MyAdapter(dt=1e-4), body, initial={...})

Each check returns (name, passed, detail); ``check_adapter`` raises AssertionError listing the failures
(``strict=False`` returns the report instead). Checks of optional parts run only when the adapter lists
the capability.
"""
from __future__ import annotations

import numpy as np

from ..body import Body, Joint


def reference_arm(n: int = 3) -> Body:
    """A planar arm of n links (shoulder - elbow - wrist like), strongly coupled, for the checks."""
    spec = [("shoulder", 2.0, 0.30, 0.15), ("elbow", 1.2, 0.27, 0.13), ("wrist", 0.6, 0.20, 0.08),
            ("tip", 0.3, 0.10, 0.05)]
    joints = []
    for k, (name, m, L, c) in enumerate(spec[:n]):
        joints.append(Joint(name, mass=m, length=c, inertia=m * c * c + m * L * L / 12,
                            parent=joints[-1].name if joints else None, link_length=L))
    return Body("reference_arm", joints)


def _initial(names, rng):
    return {nm: (float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-2.0, 2.0))) for nm in names}


def check_adapter(make, body: Body, *, initial=None, seed: int = 0, n_ctrl: int = 10, rtol: float = 1e-3,
                  strict: bool = True):
    """Run the conformance checks on a fresh adapter from ``make()``.

    make    : callable returning a new, unloaded adapter
    body    : the Body to load
    initial : {joint: (angle, speed)}; default random in (-1, 1) rad and (-2, 2) rad/s
    n_ctrl  : physics steps per control step used in the checks
    rtol    : relative tolerance of the dynamics consistency checks
    """
    rng = np.random.default_rng(seed)
    out = []

    def rec(name, ok, detail=""):
        out.append((name, bool(ok), detail))

    e = make()
    e.load(body)
    names = tuple(e.names)
    rec("names follow body order", names == tuple(j.name for j in body.joints), str(names))
    init = initial if initial is not None else _initial(names, rng)
    s0 = e.reset(init)
    q0 = np.array([init.get(nm, (0.0, 0.0))[0] for nm in names])
    v0 = np.array([init.get(nm, (0.0, 0.0))[1] for nm in names])
    rec("reset sets q, qd and t = 0", np.allclose(s0.q, q0) and np.allclose(s0.qd, v0) and s0.t == 0.0)
    s0b = e.state()
    rec("state() does not advance time", s0b.t == s0.t and np.array_equal(s0b.q, s0.q))

    try:
        e.apply({"__no_such_joint__": 1.0})
        rec("apply rejects unknown joints", False)
    except KeyError:
        rec("apply rejects unknown joints", True)

    s1 = e.step(n_ctrl)
    rec("step(n) advances n dt", abs(s1.t - n_ctrl * e.dt) < 1e-12 * max(1.0, s1.t), f"t = {s1.t}")

    tau = rng.uniform(-1.0, 1.0, len(names))
    e.reset(init)
    e.apply(tau)
    e.step(n_ctrl)
    a = e.state()
    e.reset(init)
    e.apply(tau)
    for _ in range(n_ctrl):
        e.step(1)
    b = e.state()
    rec("torque is held across steps (step(n) == n x step(1))", np.allclose(a.q, b.q, atol=1e-12)
        and np.allclose(a.qd, b.qd, atol=1e-12))

    if e.has("dynamics"):
        e.reset(init)
        M, h = e.mass_matrix(), e.bias()
        sym = np.allclose(M, M.T, atol=1e-12 * np.abs(M).max())
        pd = np.all(np.linalg.eigvalsh(0.5 * (M + M.T)) > 0)
        rec("M symmetric positive definite", sym and pd)
        # Newton: one short step under tau must give qdd = M^-1 (tau - h)
        e.reset(init)
        e.apply(tau)
        e.step(1)
        acc = (e.state().qd - v0) / e.dt
        pred = np.linalg.solve(M, tau - h)
        err = np.abs(acc - pred).max() / max(np.abs(pred).max(), 1e-9)
        rec("M qdd + h = tau over one step", err < max(rtol, 50 * e.dt), f"rel err {err:.2e}")
        # holding with tau = h from rest keeps the body still
        e.reset({nm: (init.get(nm, (0.0, 0.0))[0], 0.0) for nm in names})
        e.apply(e.bias())
        e.step(n_ctrl)
        drift = np.abs(e.state().q - q0).max()
        rec("tau = h holds a body at rest", drift < 1e-6, f"drift {drift:.1e} rad")

    if e.has("passive"):
        e.reset({nm: (init.get(nm, (0.0, 0.0))[0], 0.0) for nm in names})
        if e.has("dynamics"):
            e.set_passive(lambda q, qd, _e=e: _e.bias())
        e.apply(np.zeros(len(names)))
        e.step(n_ctrl)
        e.set_passive(None)
        drift = np.abs(e.state().q - q0).max()
        rec("passive torque applied every physics step", drift < 1e-5, f"drift {drift:.1e} rad")

    if e.has("snapshot"):
        e.reset(init)
        e.apply(tau)
        e.step(n_ctrl)
        snap = e.snapshot()
        x1 = e.step(n_ctrl)
        e.restore(snap)
        x2 = e.step(n_ctrl)
        rec("restore(snapshot) replays bit-identically", x1.t == x2.t and np.array_equal(x1.q, x2.q)
            and np.array_equal(x1.qd, x2.qd))

    if e.has("clone"):
        e.reset(init)
        e.apply(tau)
        e.step(n_ctrl)
        before = e.state()
        c = e.clone()
        c.apply(-tau)
        c.step(5 * n_ctrl)
        after = e.state()
        rec("clone is independent of the original", np.array_equal(before.q, after.q) and after.t == before.t)
        c2 = e.clone()
        y1, y2 = e.step(n_ctrl), c2.step(n_ctrl)
        rec("clone continues exactly like the original", np.array_equal(y1.q, y2.q) and np.array_equal(y1.qd, y2.qd))

    failed = [r for r in out if not r[1]]
    if strict and failed:
        raise AssertionError("adapter failed: " + "; ".join(f"{n} ({d})" for n, _, d in failed))
    return out
