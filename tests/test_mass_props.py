"""rig.build(mass_props=...): masses, centres of mass and inertia from the model's own volume
(contract v0.3, options.mass_props)."""
import numpy as np
import pytest

from ambac_py import rig
from ambac_py.server import Session


def _rod(p0, p1, r):
    """Solid cylinder from p0 to p1, radius r: volume, centroid, inertia per unit density (6)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    a = (p1 - p0) / L
    v = np.pi * r * r * L
    il = 0.5 * v * r * r                     # about the axis
    it = v * (3 * r * r + L * L) / 12.0      # across it
    I = it * np.eye(3) + (il - it) * np.outer(a, a)
    return v, (p0 + p1) / 2, [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]


def _props(model, us=1.0, extra=()):
    """A rod per simulated segment (radius 4 cm), in file units."""
    out = {}
    for nm in model.sim:
        s = model.segments[nm]
        b = model.bones[nm]
        p0 = b.P
        p1 = b.P + b.W @ (s.axis * s.length)
        v, c, I = _rod(p0 / us, p1 / us, 0.04 / us)
        out[nm] = {"volume": v, "com": list(c), "inertia": I}
    for nm, pr in extra:
        out[nm] = pr
    return out


@pytest.fixture(scope="module")
def table():
    return rig.build(rig.t_pose_skeleton(twist=True))


def test_total_is_density_times_volume(table):
    sk = rig.t_pose_skeleton(twist=True)
    props = _props(table)
    vol = sum(p["volume"] for p in props.values())
    m = rig.build(sk, mass_props=props, density=1050.0)
    assert m.mass_source == "volume"
    assert m.total_mass == pytest.approx(1050.0 * vol)
    assert sum(s.mass for s in m.segments.values()) == pytest.approx(m.total_mass)
    assert m.summary()["mass_source"] == "volume"


def test_scaled_to_total_mass(table):
    m = rig.build(rig.t_pose_skeleton(twist=True), mass_props=_props(table), total_mass=70.0)
    assert sum(s.mass for s in m.segments.values()) == pytest.approx(70.0)
    # torque limits follow the total mass, as on the table path
    t = rig.build(rig.t_pose_skeleton(twist=True), total_mass=70.0)
    assert {j.name: j.torque for j in m.joints} == pytest.approx({j.name: j.torque for j in t.joints})


def test_com_and_inertia_in_bone_frame(table):
    """Random rest rotations (twist=True): com and inertia come out in the bone's own frame."""
    m = rig.build(rig.t_pose_skeleton(twist=True), mass_props=_props(table), density=1000.0)
    for nm in ("leftUpperArm", "rightLowerLeg", "spine"):
        s = m.segments[nm]
        assert s.com == pytest.approx(s.axis * s.length / 2, abs=1e-9)
        v, _, _ = _rod([0, 0, 0], [s.length, 0, 0], 0.04)
        r, L = 0.04, s.length
        assert s.mass == pytest.approx(1000 * v)
        assert s.inertia[2] == pytest.approx(1000 * 0.5 * v * r * r)
        assert s.inertia[0] == pytest.approx(1000 * v * (3 * r * r + L * L) / 12)


def test_non_humanoid_bones_fold_into_their_parent(table):
    """The forearm twist bone is not simulated: its volume goes to the lower arm, com shifts."""
    base = _props(table)
    la = table.bones["leftLowerArm"]
    tw = table.bones["leftForeArmTwist"]
    c_tw = tw.P + np.array([0.0, 0.05, 0.0])        # a lump 5 cm above the forearm
    extra = [("leftForeArmTwist", {"volume": base["leftLowerArm"]["volume"], "com": list(c_tw),
                                   "inertia": [0.0] * 6})]
    m0 = rig.build(rig.t_pose_skeleton(twist=True), mass_props=base)
    m1 = rig.build(rig.t_pose_skeleton(twist=True), mass_props=_props(table, extra=extra))
    s0, s1 = m0.segments["leftLowerArm"], m1.segments["leftLowerArm"]
    assert s1.mass == pytest.approx(2 * s0.mass)
    want = (s0.com + la.W.T @ (c_tw - la.P)) / 2
    assert s1.com == pytest.approx(want, abs=1e-9)
    assert s1.inertia[0] > s0.inertia[0]          # parallel axis: the mass is spread


def test_unit_scale_centimetres(table):
    us = 0.01
    sk = rig.t_pose_skeleton(twist=True, unit_scale=us)
    mc = rig.build(sk, mass_props=_props(table, us=us))
    mm = rig.build(rig.t_pose_skeleton(twist=True), mass_props=_props(table))
    assert mc.total_mass == pytest.approx(mm.total_mass)
    assert mc.segments["leftUpperArm"].inertia == pytest.approx(mm.segments["leftUpperArm"].inertia)


def test_bad_props_are_refused(table):
    with pytest.raises(rig.RigError):
        rig.build(rig.t_pose_skeleton(), mass_props={"hips": {"volume": -1, "com": [0, 0, 0]}})
    with pytest.raises(rig.RigError):
        rig.build(rig.t_pose_skeleton(), mass_props={"hips": {"com": [0, 0, 0]}})
    with pytest.raises(rig.RigError):
        rig.build(rig.t_pose_skeleton(), mass_props={"nothere": {"volume": 1, "com": [0, 0, 0]}})


def test_server_model_load_with_mass_props(table):
    s = Session()
    s.hello({})
    res = s.model_load({"skeleton": rig.t_pose_skeleton(twist=True),
                        "options": {"mass_props": _props(table), "density": 1000.0}})
    assert res["mass_source"] == "volume"
    assert res["total_mass"] == pytest.approx(sum(x["mass"] for x in res["segments"]))
    st = s.check_stand({})
    assert st["standing"]
