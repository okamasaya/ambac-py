"""rig.statics: forward kinematics, standing (CoM over the support polygon) and holding (gravity torques)."""
import numpy as np
import pytest

from ambac_py import rig
from ambac_py.rig import statics as st


@pytest.fixture(scope="module")
def model():
    return rig.build(rig.t_pose_skeleton(), total_mass=60.0)


def test_gravity_torques_match_mujoco(model):
    """Hand-made statics agree with MuJoCo's bias force at rest (qd = 0) for random poses."""
    pytest.importorskip("mujoco")
    from ambac_py import engine as engines
    e = engines.make("mujoco", dt=1e-3)
    e.load(rig.to_body(model, rig.to_mjcf(model)))
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = {j.name: float(rng.uniform(j.lo, j.hi)) for j in model.joints}
        e.reset({k: (v, 0.0) for k, v in q.items()})
        h = dict(zip(e.names, e.bias()))
        g = st.gravity_torques(model, q)
        assert max(abs(h[k] - g[k]) for k in g) < 1e-6


def test_forward_rest_is_rest(model):
    p = st.forward(model, {})
    for nm in model.sim:
        assert np.allclose(p.P[nm], model.bones[nm].P)
    assert p.mass == pytest.approx(60.0)


def test_stand(model):
    a = st.stand(model, {})
    assert a["standing"] and a["margin"] > 0.05            # heel to toe, CoM above the middle
    assert sorted(a["contacts"]) == ["leftFoot", "rightFoot"]
    one = {"leftUpperLeg.x": -1.2, "leftLowerLeg.x": 1.2}  # left knee up: stands on the right foot only
    b = st.stand(model, one)
    assert b["contacts"] == ["rightFoot"] and not b["standing"]
    lean_r = st.stand(model, {**one, "spine.z": 0.4, "chest.z": 0.4})    # lean over the right foot
    lean_l = st.stand(model, {**one, "spine.z": -0.4, "chest.z": -0.4})  # lean the other way
    assert lean_r["standing"] and not lean_l["standing"]
    assert lean_l["margin"] < b["margin"] < lean_r["margin"]


def test_signed_margin_square():
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    assert st.signed_margin(np.array([0.5, 0.5]), sq) == pytest.approx(0.5)
    assert st.signed_margin(np.array([1.5, 0.5]), sq) == pytest.approx(-0.5)
    assert st.signed_margin(np.array([0.5, 0.5]), sq[:2]) < 0      # a line has no inside


def test_hold_arm_horizontal(model):
    """T-pose: the shoulder holds the whole arm out; its torque is the arm's weight x lever arm."""
    tau = st.gravity_torques(model, {})
    arm = [b for b in ("leftUpperArm", "leftLowerArm", "leftHand", "leftIndexProximal") if b in model.segments]
    m = sum(model.segments[b].mass for b in arm)
    p = st.forward(model, {})
    x = sum(model.segments[b].mass * (p.com[b][0] - p.P["leftUpperArm"][0]) for b in arm) / m
    # +z turns the left arm up: holding it out needs a positive torque about z
    assert tau["leftUpperArm.z"] == pytest.approx(m * 9.80665 * x, rel=1e-6)
    assert tau["leftUpperArm.z"] > 0
    h = st.hold(model, {})
    assert h["ok"] and h["joints"][0]["ratio"] == h["worst"]["ratio"]
