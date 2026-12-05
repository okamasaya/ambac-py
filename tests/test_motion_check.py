"""Motion check (L1 per frame) and its Maya glue, tested with a fake maya.cmds."""
import json
import math

import numpy as np
import pytest

from ambac_py import units as u
from ambac_py.integrations import maya as am
from ambac_py.motion_check import check_motion, load_config
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "integrations" / "maya" / "examples" / "arm_config.json"


def test_example_config_loads():
    cfg = load_config(EXAMPLE)
    assert cfg.names == ["R_shoulder", "R_elbow", "R_wrist"]
    assert cfg.td == pytest.approx(0.02)
    assert cfg.joints[2].brake.fuse and cfg.joints[0].attr == "rotateZ"


def test_slow_motion_is_control_fast_swing_is_not():
    cfg = load_config(EXAMPLE)
    t = np.arange(0, 1.0, 1 / 24)
    slow = {"R_shoulder": np.radians(20 * np.sin(t)), "R_elbow": np.radians(40 + 10 * np.sin(t)),
            "R_wrist": np.zeros_like(t)}
    r = check_motion(cfg, t, slow)
    assert all(lay == "control" for row in r.layer for lay in row)
    # the elbow swings at 1500 deg/s into its 145 deg end
    fast = dict(slow, R_elbow=np.radians(np.minimum(10 + 1500 * t, 144)))
    w = check_motion(cfg, t, fast).worst()
    assert w["R_elbow"][0] != "control" and w["R_elbow"][1] < 0
    assert w["R_shoulder"][0] == "control"


def test_bad_inputs():
    cfg = load_config(EXAMPLE)
    with pytest.raises(ValueError):
        check_motion(cfg, [0.0, 0.0], np.zeros((2, 3)))
    with pytest.raises(ValueError):
        check_motion(cfg, [0.0, 0.1], np.full((2, 3), math.nan))
    with pytest.raises(ValueError):
        load_config({"joints": {"j": {"lo_deg": 10, "hi_deg": 0, "torque": 1, "inertia": 1}}})


class FakeCmds:
    """The few maya.cmds calls the glue uses. Curves are degrees per frame."""

    def __init__(self, curves, time_unit="film", angle_unit="deg", rng=(1, 24)):
        self.curves, self.time_unit, self.angle_unit, self.rng = curves, time_unit, angle_unit, rng
        self.attrs = {}

    def currentUnit(self, query=True, time=False, angle=False):  # noqa: N802
        return self.time_unit if time else self.angle_unit

    def playbackOptions(self, query=True, minTime=False, maxTime=False):  # noqa: N802, N803
        return float(self.rng[0] if minTime else self.rng[1])

    def objExists(self, plug):  # noqa: N802
        return plug in self.curves

    def getAttr(self, plug, time):  # noqa: N802
        return self.curves[plug](time)

    def setAttr(self, plug, value):  # noqa: N802
        self.attrs[plug] = value


def test_maya_glue_with_fake_cmds(tmp_path):
    curves = {"R_shoulder.rotateZ": lambda f: 10.0, "R_elbow.rotateY": lambda f: min(10 + 20 * f, 144.0),
              "R_wrist.rotateZ": lambda f: 0.0}
    cmds = FakeCmds(curves)                               # film = 24 fps: elbow 20 deg/frame = 480 deg/s
    out = tmp_path / "r.csv"
    r = am.run(cmds, str(EXAMPLE), csv_path=str(out))
    assert r.frames == list(range(1, 25))
    assert r.v[2, 1] == pytest.approx(480 * u.deg)
    assert cmds.attrs["R_shoulder.overrideColor"] == am.COLOURS["control"]
    assert cmds.attrs["R_elbow.overrideColor"] != am.COLOURS["control"]
    rows = out.read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("frame,") and len(rows) == 1 + 24 * 3
    am.clear_colours(cmds, str(EXAMPLE))
    assert cmds.attrs["R_elbow.overrideEnabled"] == 0


def test_maya_units():
    assert am.fps(FakeCmds({}, time_unit="ntsc")) == 30.0
    assert am.fps(FakeCmds({}, time_unit="23.976fps")) == pytest.approx(23.976)
    assert am.angle_scale(FakeCmds({}, angle_unit="rad")) == 1.0
    with pytest.raises(ValueError):
        am.run(FakeCmds({}), str(EXAMPLE))                # joints missing in the scene


def test_config_from_json_string():
    cfg = load_config(json.dumps({"joints": {"j": {"lo_deg": -10, "hi_deg": 10, "torque": 1, "inertia": 0.1}}}))
    assert cfg.names == ["j"] and cfg.joints[0].attr == "rotateX"


def test_maya_kit_builds_and_runs_without_maya(tmp_path):
    """The zip has the layout the plugin expects, and its copy of ambac_py runs the check on its own."""
    import subprocess
    import sys
    import zipfile

    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "tools" / "make_maya_kit.py"), str(tmp_path)], check=True)
    (z,) = tmp_path.glob("ambac_maya_beta_*.zip")
    zipfile.ZipFile(z).extractall(tmp_path / "x")
    (kit,) = (tmp_path / "x").iterdir()
    for p in ("plug-ins/ambac_check.py", "scripts/ambac_py/motion_check.py", "examples/arm_config.json",
              "README.md", "BETA_TEST.md", "LICENSE"):
        assert (kit / p).is_file(), p
    compile((kit / "plug-ins" / "ambac_check.py").read_text(encoding="utf-8"), "ambac_check.py", "exec")
    code = ("import ambac_py, numpy as np; from ambac_py.motion_check import check_motion;"
            f"r = check_motion(r'{kit / 'examples' / 'arm_config.json'}', [0, 0.04], np.zeros((2, 3)));"
            "assert ambac_py.__file__.startswith(r'" + str(kit) + "'); print(r.summary())")
    out = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, r'{kit / 'scripts'}'); " + code],
                         check=True, capture_output=True, text=True)
    assert "R_elbow: control" in out.stdout


def test_still_joint_has_exactly_zero_speed():
    """F193: with frame times like (f - 1) / 24 the spacing is uneven in the last bit; the old 3-point
    formula gave a still joint a speed of about +-1e-15 and judged it against the wrong range end."""
    from ambac_py.motion_check import speeds
    t = [(f - 1) / 24.0 for f in range(1, 25)]
    q = np.full((24, 1), math.radians(10.0))
    assert np.all(speeds(t, q) == 0.0)
    cfg = load_config(EXAMPLE)
    qq = {"R_shoulder": q[:, 0], "R_elbow": np.full(24, 0.5), "R_wrist": np.zeros(24)}
    r = check_motion(cfg, t, qq)
    assert np.all(r.reserve[:, 0] == r.reserve[0, 0])          # same end (hi) at every frame


def test_beta_test_example_gives_the_documented_result():
    """BETA_TEST.md step 2 tells testers what to expect; keep it true."""
    f = np.arange(1, 25)
    el = np.where(f <= 7, (f - 1) / 6 * 145, 145.0)
    r = check_motion(EXAMPLE, (f - 1) / 24, {"R_shoulder": np.zeros(24), "R_elbow": np.radians(el),
                                              "R_wrist": np.zeros(24)}, frames=list(f))
    assert "R_elbow: ligament, -7.1 at 7" in r.summary()
    text = (EXAMPLE.parents[1] / "BETA_TEST.md").read_text(encoding="utf-8")
    assert "R_elbow: ligament, -7.1 at 7" in text
