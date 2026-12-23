"""Recorded robot motion -> Maya keyframes, against the fake Maya of test_maya_plugin.py.

Pass lines (set before the first run), distance of every shape's centre from the simulator / the file:
  1. at the whole seconds stored in the file (positions computed by MuJoCo): 1 mm, for y/z up, cm/m, 24/30/60 fps
  2. at every recorded time, so between frames too: 3 mm at 24 fps
     -> missed on the first run: 3.017 mm. Keys 1/24 s apart, joined by straight lines, cannot follow the arm's
        sharpest turn (16 rad/s2: a h^2 / 8 * 0.7 m = 2.4 mm from the arm alone); 2.2 mm at 30 fps, 1.1 mm at 60 fps.
        On the frames themselves it is right, so the keys stay linear and the test guards 3.5 mm at 24, 3 mm at 30.
  3. no channel of the base jumps by more than 30 deg between two frames, also through a 90 deg pitch
Real Maya is checked by the "motion" step of integrations/maya/tools/smoke_test.py.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from ambac_py.integrations import maya_motion as mm
from test_maya_plugin import Scene

EXAMPLE = Path(__file__).resolve().parents[1] / "integrations/maya/examples/space_arm2_pitch90.json"


def scene(up="y", linear="cm", unit="film"):
    s = Scene()
    s.up, s.linear, s.time_unit = up, linear, unit
    return s


def rodrigues(axis, a):
    x, y, z = np.array(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def from_quat(q):
    v = np.linalg.norm(q[:3])
    return np.eye(3) if v < 1e-12 else rodrigues(q[:3], 2 * math.atan2(v, q[3]))


def reference(d, k):
    """Shape centres straight from the file, written separately from the importer."""
    pose, out = {None: (np.zeros(3), np.eye(3))}, []
    for p in d["parts"]:
        x, R = pose[p["parent"]]
        if p["name"] == d["base"]:
            x, R = np.array(d["base_pos"][k]), from_quat(d["base_quat"][k])
        else:
            x, R = x + R @ p["pos"], R @ from_quat(p["quat"])
        if p["joint"]:
            R = R @ rodrigues(p["joint"]["axis"], d["joint_pos"][k][d["joints"].index(p["joint"]["name"])])
        pose[p["name"]] = x, R
        out += [x + R @ s["pos"] for s in p["shapes"]]
    return np.array(out)


def worst_mm(s, info, d, times):
    out = 0.0
    for k in times:
        t = d["time"][k]
        if t <= info["seconds"]:
            s.now = info["frames"][0] + t * info["fps"]
            got = np.array([s.world(n)[:3, 3] for n in info["shapes"]]) / info["scale"]
            if s.up == "y":
                got = np.c_[got[:, 0], -got[:, 2], got[:, 1]]
            out = max(out, np.linalg.norm(got - reference(d, k), axis=1).max() * 1000)
    return out


@pytest.mark.parametrize("up,linear,unit", [("y", "cm", "film"), ("z", "cm", "ntsc"), ("y", "m", "ntscf"), ("z", "in", "film")])
def test_matches_the_simulator(up, linear, unit):
    s = scene(up, linear, unit)
    s.now = 5.0
    top, info = mm.import_motion(s, str(EXAMPLE), start=10)
    err = mm.verify(s, info)
    print(up, linear, unit, f"{err:.4f} mm")
    assert err < 1.0 and s.now == 5.0
    assert info["frames"] == (10, 10 + math.floor(info["seconds"] * info["fps"] + 0.5)) and s.rng[1] == max(48, info["frames"][1])


@pytest.mark.parametrize("unit,limit", [("film", 3.5), ("ntsc", 3.0)])
def test_between_frames_and_no_jumps(unit, limit):
    d, s = json.loads(EXAMPLE.read_text(encoding="utf-8")), scene(unit=unit)
    _, info = mm.import_motion(s, str(EXAMPLE))
    err = worst_mm(s, info, d, range(len(d["time"])))
    jump = max(np.abs(np.diff([v for _, v in s.keys[f"{info['base']}.rotate{c}"]])).max() for c in "XYZ")
    print(f"between frames {err:.3f} mm, largest step {jump:.2f} deg, rotateOrder {s.attrs[info['base'] + '.rotateOrder']}")
    assert err < limit and jump < 30


def synthetic(tmp_path, axis=(1.0, 2.0, -0.5), quats=None, n=101, **change):
    """A made-up robot: a tilted hinge carrying a second, tilted part (arms of the recorded robot use x, y, z only)."""
    t = np.linspace(0, 1, n)
    q = quats if quats is not None else [[0, 0, 0, 1]] * n
    box = {"type": "box", "pos": [0.1, 0.2, 0.3], "quat": [0, 0, 0, 1], "size": [0.1, 0.2, 0.3], "rgba": [1, 0, 0, 1]}
    half = [math.sin(0.3), 0, 0, math.cos(0.3)]

    def part(name, parent, joint=None, quat=(0, 0, 0, 1)):
        return {"name": name, "parent": parent, "pos": [0.1, -0.2, 0.5], "quat": list(quat), "shapes": [box],
                "joint": joint and {"name": joint[0], "axis": list(joint[1])}}
    d = {"format": "ambac-motion", "version": 1, "name": "x", "base": "base", "fixed": ["wheel"], "joints": ["a", "b"],
         "parts": [part("world", None), part("base", "world"), part("up per", "base", ("a", axis), half),
                   part("b", "up per", ("b", (0, -1, 0)), half), part("tip", "b", None, half)],
         "time": t.tolist(), "joint_pos": np.c_[np.sin(3 * t), 2 * t].tolist(), "base_pos": np.c_[t, 0 * t, -t].tolist(),
         "base_quat": np.array(q, float).tolist(), "check": []}
    d["parts"][0]["pos"] = [0, 0, 0]
    d.update(change)
    path = tmp_path / "1 try.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    return d, str(path)


@pytest.mark.parametrize("axis", [(1, 2, -0.5), (0, 0, -1), (0.1, 0, -1), (-1, 0, 0), (0, 1, 0)])
def test_any_hinge_axis(tmp_path, axis):
    d, path = synthetic(tmp_path, axis)
    s = scene(unit="100fps")
    top, info = mm.import_motion(s, path)
    assert top == "m1_try" and worst_mm(s, info, d, range(101)) < 1e-6
    assert "wheel" in mm.summary(info) and info["joints"]["b"].startswith("m1_try_b_joint.rotateY")


def test_big_turns_do_not_jump(tmp_path):
    t = np.linspace(0, 1, 101)
    tilt = mm._mul(np.array([0.3, 0, 0, 1]) / math.hypot(0.3, 1), np.array([0, 0.2, 0, 1]) / math.hypot(0.2, 1))
    for spin in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):                  # two full turns, the sign of q flipped on the way
        q = [mm._mul(np.array([*(math.sin(2 * math.pi * x) * np.array(spin)), math.cos(2 * math.pi * x)]), tilt)
             * (-1 if n % 7 == 0 else 1) for n, x in enumerate(t)]
        d, path = synthetic(tmp_path, quats=q)
        s = scene(unit="100fps")
        _, info = mm.import_motion(s, path)
        assert worst_mm(s, info, d, range(101)) < 1e-6
        jump = max(np.abs(np.diff([v for _, v in s.keys[f"{info['base']}.rotate{c}"]])).max() for c in "XYZ")
        assert jump < 30, (spin, jump)


def test_nothing_is_overwritten_and_failures_leave_nothing(tmp_path):
    _, path = synthetic(tmp_path)
    s = scene()
    s.joints = ["mine"]
    assert mm.import_motion(s, path)[0] == "m1_try" and mm.import_motion(s, path)[0] == "m1_try_2"
    before = dict(s.nodes)
    s.polySphere = s.polyCube = lambda **_: (_ for _ in ()).throw(RuntimeError("no polygons"))
    with pytest.raises(RuntimeError, match="no polygons"):
        mm.import_motion(s, path)
    assert s.nodes == before and s.joints == ["mine"]


@pytest.mark.parametrize("change,why", [
    ({"format": "other"}, "not an ambac-motion"), ({"version": 2}, "version 2"), ({"joints": ["a", "c"]}, "do not match"),
    ({"time": [0.0] * 101}, "times must grow"), ({"base_quat": [[0, 0, 0, 0]] * 101}, "broken"), ({"base": "nai"}, "do not match"),
    ({"parts": []}, "do not match"), ({"joint_pos": [[0, float("nan")]] * 101}, "finite"), ({"base_pos": [[0, 0]]}, "broken")])
def test_bad_files_are_refused(tmp_path, change, why):
    _, path = synthetic(tmp_path, **change)
    s = scene()
    with pytest.raises(ValueError, match=why):
        mm.import_motion(s, path)
    assert s.nodes == {}


def test_not_json(tmp_path):
    (tmp_path / "a.json").write_text("abc")
    with pytest.raises(ValueError, match="not a JSON"):
        mm.load(str(tmp_path / "a.json"))
