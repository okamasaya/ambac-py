"""Rig: skeleton -> RigModel -> MJCF (spec/viewer_api.md 3, 6)."""
import numpy as np
import pytest

from ambac_py import rig
from ambac_py.rig import humanoid as H
from ambac_py.rig.segments import DE_LEVA_1996, WHOLE_BODY, segment

VARIANTS = [dict(), dict(names="mixamo"), dict(twist=True), dict(unit_scale=0.01, facing="-z", twist=True,
                                                                  names="mixamo"), dict(tag_humanoid=True)]


@pytest.mark.parametrize("sex", ["male", "female"])
def test_de_leva_fractions_sum(sex):
    t = DE_LEVA_1996[sex]
    # male 100.00 %, female 99.99 % (rounding in the table, or a transcription slip: see segments.py)
    assert sum(segment(sex, s)[0] for s in WHOLE_BODY) == pytest.approx(1.0, abs=1.5e-4)
    parts = t["upper_trunk"][0] + t["mid_trunk"][0] + t["lower_trunk"][0]
    assert parts == pytest.approx(t["trunk"][0], abs=1e-9)


@pytest.mark.parametrize("name,expect", [
    ("mixamorig:LeftArm", "leftUpperArm"), ("mixamorig:RightForeArm", "rightLowerArm"),
    ("mixamorig:LeftUpLeg", "leftUpperLeg"), ("mixamorig:LeftLeg", "leftLowerLeg"),
    ("mixamorig:LeftToeBase", "leftToes"), ("mixamorig:Spine1", "chest"), ("mixamorig:Hips", "hips"),
    ("J_Bip_L_UpperArm", "leftUpperArm"), ("J_Bip_C_Hips", "hips"), ("UpperArm_R", "rightUpperArm"),
    ("Left_Thigh", "leftUpperLeg"), ("mixamorig:LeftHandIndex1", None), ("mixamorig:LeftToe_End", None),
    ("Arm", None), ("LeftHead", None)])
def test_guess(name, expect):
    assert H.guess(name) == expect


def test_right_mirrors_left():
    for b in ("UpperArm", "LowerArm", "Hand", "UpperLeg", "Foot"):
        L, Rr = H.default_rom("left" + b), H.default_rom("right" + b)
        for ax in L:
            if ax == "x":
                assert Rr[ax] == L[ax]
            else:
                assert Rr[ax] == pytest.approx((-L[ax][1], -L[ax][0]))


@pytest.mark.parametrize("kw", VARIANTS)
def test_build(kw):
    m = rig.build(rig.t_pose_skeleton(**kw), total_mass=70.0)
    assert len(m.sim) == 22 and m.sim[0] == m.hmap["hips"]
    assert sum(s.mass for s in m.segments.values()) == pytest.approx(70.0)
    assert all(s.mass > 0 and np.all(s.inertia > 0) for s in m.segments.values())
    assert m.height == pytest.approx(1.748, abs=0.01)
    # the twist bone between forearm and hand is not simulated, the finger neither
    assert not any("Twist" in n or "Index" in n for n in m.sim)


@pytest.mark.parametrize("kw", VARIANTS[:4])
def test_pose_roundtrip(kw):
    m = rig.build(rig.t_pose_skeleton(**kw))
    rng = np.random.default_rng(3)
    for _ in range(10):
        q = {j.name: rng.uniform(j.lo, j.hi) for j in m.joints}
        loc = m.local_rotations(m.world_rotations(q), list(m.bones))
        q2 = m.angles_from_locals(loc)
        assert max(abs(q2[k] - q[k]) for k in q) < 1e-8


def test_missing_bones_reported():
    sk = rig.t_pose_skeleton()
    sk["bones"] = [b for b in sk["bones"] if b["name"] not in ("leftHand", "leftHandIndex1")]
    for b in sk["bones"]:
        if b["parent"] == "leftHand":
            b["parent"] = "leftForeArmTwist"
    with pytest.raises(rig.RigError) as e:
        rig.build(sk)
    assert e.value.missing == ["leftHand"]


def test_bad_input():
    sk = rig.t_pose_skeleton()
    sk["bones"][3]["t"] = [float("nan"), 0, 0]
    with pytest.raises(rig.RigError):
        rig.build(sk)
    with pytest.raises(rig.RigError):
        rig.build(rig.t_pose_skeleton(), total_mass=-1)


def test_knee_flexion_moves_foot_back():
    """Body-frame sign conventions (spec 6): knee x > 0 bends the shank backwards (-Z)."""
    for facing in ("+z", "-z"):
        m = rig.build(rig.t_pose_skeleton(facing=facing, twist=True))
        W = m.world_rotations({"leftLowerLeg.x": np.radians(90)})
        knee = m.bones[m.hmap["leftLowerLeg"]]
        shank = W[knee.name] @ (knee.W.T @ (m.bones[m.hmap["leftFoot"]].P - knee.P))
        back = -(m.F[:, 2])
        assert shank @ back > 0.3


def test_gltf_reader(tmp_path):
    """A minimal VRM 1.0 style .glb (JSON chunk only) is read with its humanoid map and facing."""
    import json
    import struct
    sk = rig.t_pose_skeleton(twist=True)
    nodes, index = [], {}
    for i, b in enumerate(sk["bones"]):
        index[b["name"]] = i
        nodes.append({"name": b["name"], "translation": b["t"], "rotation": b["r"], "children": []})
    for b in sk["bones"]:
        if b["parent"] is not None:
            nodes[index[b["parent"]]]["children"].append(index[b["name"]])
    hb = {h: {"node": index[h]} for h in H.BONES}
    doc = {"asset": {"version": "2.0"}, "nodes": nodes, "scenes": [{"nodes": [0]}],
           "extensions": {"VRMC_vrm": {"humanoid": {"humanBones": hb}}}}
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    data = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js)) + struct.pack("<II", len(js), 0x4E4F534A) + js
    p = tmp_path / "t.vrm"
    p.write_bytes(data)
    sk2 = rig.load_skeleton(str(p))
    assert sk2["vrm"] == "1.0" and sk2["facing"] == "+z"
    m = rig.build(sk2)
    assert m.hmap["leftUpperArm"] == "leftUpperArm"
    with pytest.raises(rig.GltfError):
        rig.load_skeleton(str(tmp_path / "x.fbx"))


def test_mjcf_matches_own_kinematics():
    mujoco = pytest.importorskip("mujoco")
    for kw in VARIANTS[:4]:
        m = rig.build(rig.t_pose_skeleton(**kw))
        mm = mujoco.MjModel.from_xml_string(rig.to_mjcf(m))
        d = mujoco.MjData(mm)
        rng = np.random.default_rng(1)
        q = {j.name: rng.uniform(j.lo, j.hi) for j in m.joints}
        for nm, v in q.items():
            d.qpos[mm.jnt_qposadr[mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_JOINT, nm)]] = v
        mujoco.mj_kinematics(mm, d)
        W = m.world_rotations(q)
        for nm in m.sim:
            bid = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, nm)
            assert np.abs(d.xmat[bid].reshape(3, 3) - W[nm]).max() < 1e-7
        assert mm.body_subtreemass[0] == pytest.approx(60.0)
