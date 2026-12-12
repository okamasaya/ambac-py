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


# ---- video ---------------------------------------------------------------------------------------
def _motion(m, n=20, noise=0.01, seed=0):
    """Landmarks of a slow arm raise (0 -> 60 deg sideways) with MediaPipe-like noise [m]."""
    rng = np.random.default_rng(seed)
    qs, W = [], []
    for k in range(n):
        q = {"leftUpperArm.z": -np.radians(60) * k / (n - 1)}
        qs.append(q)
        W.append(photo.landmarks_from_rig(m, q) + rng.normal(0, noise, (33, 3)))
    return qs, W


def test_smoothing_takes_out_the_shake():
    m = _rig()
    qs, W = _motion(m)
    V = [np.ones(33)] * len(W)
    raw = [q for q, _ in photo.fit_sequence(m, W, V)]
    sm = [q for q, _ in photo.fit_sequence(m, *photo.smooth(W, V, 2))]
    assert photo.jitter_deg(sm) < 0.7 * photo.jitter_deg(raw)
    # the slow raise itself survives the smoothing (end within 6 deg of 60)
    assert abs(np.degrees(sm[-2]["leftUpperArm.z"]) + 60 * (len(W) - 2) / (len(W) - 1)) < 6


def test_frame_without_person_keeps_the_pose():
    m = _rig()
    _, W = _motion(m, n=5, noise=0.0)
    W[2] = None
    V = [np.ones(33), np.ones(33), None, np.ones(33), np.ones(33)]
    seq = photo.fit_sequence(m, W, V)
    assert seq[2][1] is None and seq[2][0] == seq[1][0]


def test_session_from_video_landmarks():
    pytest.importorskip("mujoco")
    from ambac_py.server.session import Session
    s = Session()
    s.model_load({"skeleton": rig.t_pose_skeleton(names="mixamo", twist=True, unit_scale=0.01),
                  "options": {"root": "fixed", "floor": True}})
    _, W = _motion(s.rig, n=8, noise=0.005)
    r = s.pose_from_video({"landmarks": [{"t": 0.1 * k, "world": w.tolist()} for k, w in enumerate(W)], "smooth": 0.2})
    assert r["summary"]["frames"] == 8 and r["summary"]["found"] == 8
    assert r["smooth_frames"] == 2
    f = r["frames"][-1]
    assert f["stand"]["standing"] and set(f["bones"]) == set(s.rig.sim)
    assert f["angles"]["mixamorig:LeftArm"]["z"] < -0.7


def test_png_and_video_reading(tmp_path):
    import zlib
    img = np.zeros((6, 8, 3), np.uint8)
    img[:, :4] = 255
    b = photo.png_bytes(img)
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    idat = b[b.index(b"IDAT") + 4:b.index(b"IEND") - 8]
    assert len(zlib.decompress(idat)) == 6 * (1 + 8 * 3)
    av = pytest.importorskip("av")
    path = tmp_path / "t.mp4"
    with av.open(str(path), "w") as out:
        st = out.add_stream("mpeg4", rate=30)
        st.width, st.height, st.pix_fmt = 64, 48, "yuv420p"
        for k in range(60):                                   # 2 s at 30 fps
            fr = av.VideoFrame.from_ndarray(np.full((48, 64, 3), k * 4, np.uint8), format="rgb24")
            for p in st.encode(fr):
                out.mux(p)
        for p in st.encode():
            out.mux(p)
    frames = list(photo.read_video(str(path), fps=10, max_frames=100))
    assert 19 <= len(frames) <= 21                             # 10 per second
    assert frames[0][1].shape == (48, 64, 3)
    with pytest.raises(photo.PhotoError):
        list(photo.read_video(str(tmp_path / "none.mp4")))
