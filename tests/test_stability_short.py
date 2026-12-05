"""V5 (short version, runs in CI): bad inputs are rejected, random states give no NaN, a braking loop
settles. The long versions (24 h equivalent, fuzzing, sanitizers) are H1 / H2 in spec/HEAVY_WORK.md."""
import math

import numpy as np
import pytest

from ambac_py.braking import (
    LAYERS,
    BrakeJoint,
    l1_assess,
    l2_allocate,
    lookahead,
    per_joint_brake,
    whip_assess,
)
from ambac_py.engine.contract import reference_arm
from ambac_py.engine.dummy import DummyEngine

J3 = [BrakeJoint("shoulder", -1.6, 2.6, 60.0, 60.0), BrakeJoint("elbow", 0.0, 2.5, 35.0, 35.0, wn=60.0),
      BrakeJoint("wrist", -1.2, 1.4, 8.0, 8.0, fuse=True)]


def _dyn(q, v):
    e = DummyEngine(dt=1e-4)
    e.load(reference_arm(3))
    e.reset({n: (a, b) for n, a, b in zip(e.names, q, v)})
    return e, e.mass_matrix(), e.bias()


@pytest.mark.parametrize("kw", [{"lo": 1.0, "hi": 1.0}, {"lo": 2.0, "hi": 1.0}, {"tau_pos": 0.0}, {"tau_neg": -1.0},
                                {"stroke": 0.0}, {"lo": math.nan}, {"hi": math.inf}, {"wn": 0.0}])
def test_brakejoint_rejects_bad_values(kw):
    base = {"name": "j", "lo": -1.0, "hi": 1.0, "tau_pos": 5.0, "tau_neg": 5.0}
    with pytest.raises(ValueError):
        BrakeJoint(**{**base, **kw})


def test_brakejoint_accepts_ideal_servo():
    BrakeJoint("j", -1.0, 1.0, 5.0, 5.0, wn=math.inf)


@pytest.mark.parametrize("bad", ["q", "v", "M", "h"])
@pytest.mark.parametrize("val", [math.nan, math.inf])
def test_nan_inputs_rejected(bad, val):
    q, v = np.array([0.3, 0.8, -0.2]), np.array([1.0, -2.0, 0.5])
    _, M, h = _dyn(q, v)
    args = {"q": q.copy(), "v": v.copy(), "M": M.copy(), "h": h.copy()}
    args[bad].flat[0] = val
    calls = [("q", lambda a: l1_assess(J3, a["q"], a["v"], np.diag(a["M"]), a["h"])),
             ("q", lambda a: whip_assess(J3, a["q"], a["v"], a["M"], a["h"])),
             ("q", lambda a: l2_allocate(J3, a["q"], a["v"], a["M"], a["h"])),
             ("", lambda a: per_joint_brake(J3, a["v"], a["M"], a["h"])),     # takes no q
             ("q", lambda a: lookahead(J3, a["q"], a["v"], a["M"], a["h"], horizon=0.01))]
    for uses_q, f in calls:
        if bad == "q" and not uses_q:
            continue
        with pytest.raises(ValueError):
            f(args)


def test_random_states_finite():
    rng = np.random.default_rng(5)
    tp, tn = np.array([j.tau_pos for j in J3]), np.array([j.tau_neg for j in J3])
    for _ in range(200):
        q = rng.uniform([-1.6, 0.0, -1.2], [2.6, 2.5, 1.4])
        v = rng.uniform(-30, 30, 3)
        _, M, h = _dyn(q, v)
        r1 = l1_assess(J3, q, v, np.diag(M), h, td=0.02)
        rw = whip_assess(J3, q, v, M, h, td=0.02)
        r2 = l2_allocate(J3, q, v, M, h)
        tau = per_joint_brake(J3, v, M, h)
        la = lookahead(J3, q, v, M, h, td=0.02, horizon=0.1)
        for x in (r1.dist, r1.theta_m, r1.reserve, r1.v_entry, r1.cap, rw.reserve, rw.v_entry,
                  r2.tau, r2.acc, r2.v_entry, tau, la.pen_max):
            assert np.all(np.isfinite(x))
        assert not np.any(np.isnan(r2.stop_dist))       # inf allowed: not decelerating
        assert set(r1.layer + rw.layer + r2.layer) <= set(LAYERS)
        for t in (r2.tau, tau):
            assert np.all(t <= tp + 1e-9) and np.all(t >= -tn - 1e-9)


def test_braking_loop_settles():
    """Closed loop at 1 kHz on the dummy arm: per-joint braking from a fast swing comes to rest, no NaN."""
    e, _, _ = _dyn([0.5, 1.0, 0.0], [8.0, -6.0, 12.0])
    for _ in range(2000):                                  # 2 s
        s = e.state()
        e.apply(per_joint_brake(J3, s.qd, e.mass_matrix(), e.bias()))
        e.step(10)
        assert np.all(np.isfinite(e.state().q))
    assert np.max(np.abs(e.state().qd)) < 1e-3


def test_l2_falls_back_on_ill_conditioned_M():
    """Spec 1.3: above the condition-number limit L2 does not invert M; it brakes every moving joint alone."""
    q, v = np.array([0.3, 0.8, -0.2]), np.array([2.0, -1.0, 0.0])
    _, M, h = _dyn(q, v)
    assert l2_allocate(J3, q, v, M, h).fallback is None
    Ms = M.copy()
    Ms[2, :], Ms[:, 2] = Ms[1, :], Ms[:, 1]           # joint 3 a copy of joint 2: nearly singular
    Ms[2, 2] = Ms[1, 1] * (1 + 1e-10)
    r = l2_allocate(J3, q, v, Ms, h)
    assert r.fallback == "ill_conditioned"
    assert r.tau[0] == -J3[0].tau_neg and r.tau[1] == J3[1].tau_pos and r.tau[2] == h[2]
    assert np.all(np.isfinite(r.tau)) and np.all(np.isfinite(r.acc))
    assert l2_allocate(J3, q, v, M, h, cond_max=1.0).fallback == "ill_conditioned"
