"""Pose from a photo (contract v0.4, pose.from_image): the fit, without MediaPipe.

Synthetic landmarks come from the rig itself (rig.photo.landmarks_from_rig), so the fit must find the
limb directions again. MediaPipe itself is tested only where it is installed."""
import numpy as np
import pytest

from ambac_py import rig
from ambac_py.rig import photo


def _rig():
    return rig.build(rig.t_pose_skeleton(names="mixamo", twist=True, unit_scale=0.01), root="fixed", floor=True)


def _random_q(m, seed, scale=0.6):
    rng = np.random.default_rng(seed)
    return {j.name: float(rng.uniform(j.lo * scale, j.hi * scale)) for j in m.joints if not j.humanoid.endswith("Toes")}


@pytest.mark.parametrize("seed", [0, 1])
def test_round_trip_directions(seed):
    m = _rig()                                  # Mixamo bone names: the fit works on humanoid names
    q = _random_q(m, seed)
    qf, rep = photo.fit(m, photo.landmarks_from_rig(m, q))
    assert rep["hidden"] == []
    assert rep["rms_deg"] < 1.0, rep
    P0, P1 = photo._Hum(m, q).P, photo._Hum(m, qf).P
    for b in ("leftHand", "rightHand", "leftFoot", "rightFoot", "head"):
        assert np.linalg.norm(P0[b] - P1[b]) < 0.08, b


def test_yaw_is_removed():
    m = _rig()
    q = {k: v for k, v in _random_q(m, 3).items() if "Leg" not in k and "Foot" not in k}  # both feet down
    W = photo.landmarks_from_rig(m, q)
    c, s = np.cos(0.6), np.sin(0.6)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])       # person turned 34 deg about the vertical
    qf, rep = photo.fit(m, W @ Ry.T)
    assert abs(abs(rep["yaw"]) - np.degrees(0.6)) < 0.5
    assert rep["rms_deg"] < 1.0


def test_hidden_limb_keeps_current_angles():
    m = _rig()
    q = _random_q(m, 4)
    W = photo.landmarks_from_rig(m, q)
    vis = np.ones(33)
    vis[photo.I["leftElbow"]] = 0.1                          # elbow hidden behind the body
    q0 = {"leftLowerArm.y": -0.5}
    qf, rep = photo.fit(m, W, vis, q0=q0)
    assert {"leftUpperArm", "leftLowerArm"} <= set(rep["hidden"])
    assert qf["leftLowerArm.y"] == pytest.approx(-0.5)


def test_angles_stay_in_range_and_report_limits():
    m = _rig()
    q = {"leftUpperLeg.z": np.radians(80)}                   # 80 deg sideways: beyond the 45 deg range
    lim = {j.name: j for j in m.joints}
    lim["leftUpperLeg.z"].hi = np.radians(100)               # make the landmarks with a wider range ...
    W = photo.landmarks_from_rig(m, q)
    lim["leftUpperLeg.z"].hi = np.radians(45)                # ... and fit with the normal one
    qf, rep = photo.fit(m, W)
    for j in m.joints:
        if j.name in qf:
            assert j.lo - 1e-9 <= qf[j.name] <= j.hi + 1e-9
    assert "leftUpperLeg.z" in rep["at_limit"]
    assert rep["worst"] == "leftUpperLeg"


def test_planted_feet_meet_the_floor():
    m = _rig()
    q = {"leftUpperLeg.x": -0.4, "leftLowerLeg.x": 0.8, "leftFoot.x": -0.4}   # left knee bent, foot flat
    W = photo.landmarks_from_rig(m, q)
    lift = W[photo.I["rightHeel"], 1] - W[photo.I["leftHeel"], 1]          # MediaPipe y is down
    assert abs(lift) > 0.05                                                  # the left foot is up: not planted
    qf, rep = photo.fit(m, W)
    assert rep["planted"] == ["right"]                                      # only the right foot is down
    W2 = W.copy()
    for n in ("leftHeel", "leftFootIndex", "leftAnkle"):
        W2[photo.I[n], 1] += lift                                            # now the photo has both feet down
    qf, rep = photo.fit(m, W2)
    assert rep["planted"] == ["left", "right"]
    P = photo._Hum(m, qf).P
    assert abs(P["leftFoot"][1] - P["rightFoot"][1]) < 0.01


def test_bad_input():
    m = _rig()
    with pytest.raises(photo.PhotoError):
        photo.fit(m, np.zeros((10, 3)))


def test_session_from_landmarks():
    pytest.importorskip("mujoco")
    from ambac_py.server.session import Session
    s = Session()
    s.model_load({"skeleton": rig.t_pose_skeleton(names="mixamo", twist=True, unit_scale=0.01),
                  "options": {"root": "fixed", "floor": True}})
    q = {k: v for k, v in _random_q(s.rig, 5, scale=0.3).items() if "Leg" not in k and "Foot" not in k}
    W = photo.landmarks_from_rig(s.rig, q)
    r = s.pose_from_image({"landmarks": {"world": W.tolist(), "visibility": [1.0] * 33}})
    assert r["fit"]["rms_deg"] < 1.0, r["fit"]
    assert r["fit"]["planted"] == ["left", "right"]
    assert set(r["bones"]) == set(s.rig.sim)
    st = s.check_stand({"use": "target"})
    assert st["standing"] and {"mixamorig:LeftFoot", "mixamorig:RightFoot"} <= set(st["contacts"])


def test_mediapipe_detect_if_installed(tmp_path):
    pytest.importorskip("mediapipe")
    with pytest.raises(photo.PhotoError):
        photo.detect(str(tmp_path / "missing.jpg"))


def test_model_path_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("AMBAC_POSE_MODEL", str(tmp_path / "none.task"))
    with pytest.raises(photo.PhotoError):
        photo.model_path()
    f = tmp_path / "m.task"
    f.write_bytes(b"x")
    monkeypatch.setenv("AMBAC_POSE_MODEL", str(f))
    assert photo.model_path() == str(f)
