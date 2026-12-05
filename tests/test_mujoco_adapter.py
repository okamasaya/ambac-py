import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

import ambac_py as ambac  # noqa: E402
from ambac_py.engine import DummyEngine, make  # noqa: E402
from ambac_py.engine.contract import check_adapter, reference_arm  # noqa: E402
from ambac_py.engine.mujoco import MujocoEngine  # noqa: E402


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_mujoco_passes_contract(n):
    rep = check_adapter(lambda: MujocoEngine(dt=1e-4), reference_arm(n))
    assert all(ok for _, ok, _ in rep)


def test_mujoco_matches_dummy_on_planar_arm():
    """Same planar body on both engines: the closed-form dummy and MuJoCo agree (M, h and motion)."""
    body = reference_arm(3)
    init = {"shoulder": (0.6, 2.0), "elbow": (-0.4, -3.0), "wrist": (0.9, 4.0)}
    a, b = DummyEngine(dt=1e-4), MujocoEngine(dt=1e-4)
    for e in (a, b):
        e.load(body)
        e.reset(init)
    assert np.allclose(a.mass_matrix(), b.mass_matrix(), rtol=1e-10, atol=1e-12)
    assert np.allclose(a.bias(), b.bias(), rtol=1e-9, atol=1e-10)
    tau = np.array([3.0, -1.0, 0.5])
    for e in (a, b):
        e.apply(tau)
        e.step(5000)
    assert np.allclose(a.state().q, b.state().q, atol=1e-6)


def test_make_and_runmanager_with_mujoco():
    class Arm(ambac.BodyConstruction):
        def construct(self):
            return reference_arm(2)
    run = ambac.RunManager(engine="mujoco", dt=1e-3)
    run.set_user(Arm(), motion=ambac.MotionGenerator(initial_angle=0.2))
    res = run.beam_on(duration=0.5)
    assert res.trials[0].q["shoulder"].shape == (501,)
    assert isinstance(make("mujoco", dt=1e-3), MujocoEngine)


def test_mjcf_source_and_joint_map():
    xml = """<mujoco><option timestep="0.001"/><worldbody><body name="b"><joint name="hj" type="hinge" axis="0 1 0"/>
    <inertial pos="0 0 -0.2" mass="1" diaginertia="0.01 0.01 0.01"/></body></worldbody></mujoco>"""
    body = ambac.Body("p", [ambac.Joint("hinge", 1.0, 0.2)], source=xml)
    e = MujocoEngine(joint_map={"hinge": "hj"})
    e.load(body)
    assert e.dt == pytest.approx(1e-3) and e.names == ("hinge",)
    with pytest.raises(KeyError):
        MujocoEngine().load(ambac.Body("p", [ambac.Joint("nope", 1.0, 0.2)], source=xml))


def test_attach_reads_live_data_and_lookahead_leaves_it():
    from ambac_py.braking import BrakeJoint, lookahead_engine
    e = MujocoEngine(dt=1e-4)
    e.load(reference_arm(3))
    e.reset({"shoulder": (0.0, 8.0)})
    w = MujocoEngine.attach(e.m, e.d, e.names)
    assert np.array_equal(w.state().qd, e.state().qd)
    joints = [BrakeJoint(n, -2.5, 2.5, 20.0, 20.0) for n in e.names]
    before = e.state()
    lookahead_engine(w, joints, horizon=0.05)
    assert np.array_equal(e.state().q, before.q) and e.state().t == before.t
